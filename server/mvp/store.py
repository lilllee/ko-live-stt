"""Meeting sessions on disk: one folder per session under the store root.

  <root>/<YYYYMMDD_HHMMSS>_<id[:8]>/meta.json         id, created_unix_ms, model, options, speakers, summary info
                                    transcript.jsonl   one JSON object per line, append-only:
                                                         {"type":"final", utt_id, source, start_ms, end_ms, text, ...}
                                                         {"type":"revise", utt_id, parts:[final-like dicts]}
                                                         {"type":"speaker", utt_id, speaker, delay_ms}
                                                         {"type":"gap"|"reconnect", ...}
                                                         {"type":"fix", utt_id, speaker|null}   the user's own label
                                                         {"type":"relabel", labels:{utt_id:{speaker,unsure}}|null}
                                                           labels made from the fixes (the last one counts; null = undone)
                                    <source>.raw       s16le 16 kHz mono, written at absolute stream positions
                                    summary.md

start_ms/end_ms are positions in that source's audio stream (ms). A final whose span overlaps an already kept final
of the same source by >= 50 % of its own span is a duplicate (re-transcription after a reconnect) and is refused.
The gateway runs on one event loop, so no locking; every write is flushed right away.
"""
import datetime
import io
import json
import os
import re
import time
import wave
from typing import Callable

import numpy as np

SESSION_ID_RE = re.compile(r"^[0-9a-fA-F-]{8,64}$")
SR = 16000
SOURCE_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def _check_id(session_id: str):
    if not isinstance(session_id, str) or not SESSION_ID_RE.match(session_id):
        raise ValueError(f"bad session id: {session_id!r}")


def _check_source(source: str):
    if not isinstance(source, str) or not SOURCE_RE.match(source):
        raise ValueError(f"bad source: {source!r}")


class SessionStore:
    def __init__(self, root: str, now: Callable[[], float] = time.time):
        self.root, self.now = root, now
        os.makedirs(root, exist_ok=True)
        self.dirs = {}            # id -> folder name
        self.spans = {}           # id -> {source: [(start_ms, end_ms)]}  kept finals, for dedup
        for d in sorted(os.listdir(root)):
            p = os.path.join(root, d, "meta.json")
            if os.path.exists(p):
                try:
                    with open(p) as f:
                        self.dirs[json.load(f)["id"]] = d
                except Exception:
                    pass

    # ---- paths / meta
    def _dir(self, session_id: str) -> str:
        _check_id(session_id)
        if session_id not in self.dirs:
            raise KeyError(session_id)
        return os.path.join(self.root, self.dirs[session_id])

    def open(self, session_id: str, meta: dict) -> str:
        _check_id(session_id)
        if session_id not in self.dirs:
            t = self.now()
            name = f"{datetime.datetime.fromtimestamp(t):%Y%m%d_%H%M%S}_{session_id[:8]}"
            os.makedirs(os.path.join(self.root, name), exist_ok=True)
            self.dirs[session_id] = name
            self._write_meta(session_id, {**meta, "id": session_id, "created_unix_ms": int(t * 1000)})
        else:
            m = self.meta(session_id)
            self._write_meta(session_id, {**m, **{k: v for k, v in meta.items() if k not in ("id", "created_unix_ms")}})
        return self.dirs[session_id]

    def meta(self, session_id: str) -> dict:
        with open(os.path.join(self._dir(session_id), "meta.json")) as f:
            return json.load(f)

    def _write_meta(self, session_id: str, m: dict):
        p = os.path.join(self._dir(session_id), "meta.json")
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(m, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)

    def update_meta(self, session_id: str, patch: dict) -> dict:
        m = {**self.meta(session_id), **patch}
        self._write_meta(session_id, m)
        return m

    # ---- transcript
    def _lines(self, session_id: str) -> list:
        p = os.path.join(self._dir(session_id), "transcript.jsonl")
        if not os.path.exists(p):
            return []
        out = []
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass            # a torn last line after a crash
        return out

    def _append(self, session_id: str, obj: dict):
        with open(os.path.join(self._dir(session_id), "transcript.jsonl"), "a") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            f.flush()

    def _spans(self, session_id: str) -> dict:
        if session_id not in self.spans:
            sp = {}
            for o in self._lines(session_id):
                if o.get("type") == "final":
                    sp.setdefault(o["source"], []).append((o["start_ms"], o["end_ms"]))
            self.spans[session_id] = sp
        return self.spans[session_id]

    def append_final(self, session_id: str, rec: dict) -> bool:
        for k in ("utt_id", "source", "start_ms", "end_ms", "text"):
            if k not in rec:
                raise ValueError(f"final without {k}")
        _check_source(rec["source"])
        a0, a1 = rec["start_ms"], rec["end_ms"]
        spans = self._spans(session_id).setdefault(rec["source"], [])
        for b0, b1 in spans:
            ov = min(a1, b1) - max(a0, b0)
            # duplicate = mostly inside a stored final; a longer new final that also holds new speech is kept
            if ov > 0 and ov >= 0.5 * max(1, a1 - a0):
                return False
        spans.append((a0, a1))
        self._append(session_id, {"type": "final", **rec})
        return True

    def append_event(self, session_id: str, ev: dict) -> None:
        if "type" not in ev:
            raise ValueError("event without type")
        self._append(session_id, ev)

    def _current(self, session_id: str) -> list:
        """Finals with revisions and speaker events applied (empty texts included), in file order. A label the user
        set (speaker_by "user") beats a re-labeled one ("auto", with speaker_unsure), which beats the live one."""
        utts, order, fixes, auto = {}, [], {}, {}
        for o in self._lines(session_id):
            t = o.get("type")
            if t == "final":
                u = {k: v for k, v in o.items() if k != "type"}
                utts[u["utt_id"]] = u; order.append(u["utt_id"])
            elif t == "revise" and o.get("utt_id") in utts:
                i = order.index(o["utt_id"])
                del utts[o["utt_id"]]
                new_ids = []
                for p in o.get("parts", []):
                    u = {**p, "revised_from": o["utt_id"]}
                    utts[u["utt_id"]] = u; new_ids.append(u["utt_id"])
                order[i:i + 1] = new_ids
            elif t == "speaker" and o.get("utt_id") in utts:
                utts[o["utt_id"]]["speaker"] = o.get("speaker")
            elif t == "fix":
                fixes[o["utt_id"]] = o.get("speaker")
            elif t == "relabel":
                auto = o.get("labels") or {}
        for i, u in utts.items():
            if fixes.get(i):
                u.update(speaker=fixes[i], speaker_by="user")
            elif i in auto:
                u.update(speaker=auto[i]["speaker"], speaker_by="auto", speaker_unsure=auto[i]["unsure"])
        return [utts[i] for i in order if i in utts]

    def finals_since(self, session_id: str, source: str, from_ms: int) -> list:
        return [u for u in self._current(session_id)
                if u.get("source") == source and u["end_ms"] > from_ms and (u.get("text") or "").strip()]

    def utterances(self, session_id: str) -> list:
        us = [u for u in self._current(session_id) if (u.get("text") or "").strip()]
        return sorted(us, key=lambda u: (u.get("start_unix_ms", u["start_ms"]), u["start_ms"]))

    def events(self, session_id: str, kind: str) -> list:
        return [o for o in self._lines(session_id) if o.get("type") == kind]

    def list(self) -> list:
        out = []
        for sid in list(self.dirs):
            try:
                m = self.meta(sid)
                cur = self._current(sid)
            except Exception:
                continue
            us = [u for u in cur if (u.get("text") or "").strip()]
            us.sort(key=lambda u: (u.get("start_unix_ms", u["start_ms"]), u["start_ms"]))
            out.append({"id": sid, "dir": self.dirs[sid], "created_unix_ms": m.get("created_unix_ms"),
                        "duration_ms": max([u["end_ms"] for u in cur] or [0]), "n_utts": len(us),
                        "preview": (us[0]["text"] if us else "")[:40], "has_summary": bool(m.get("summary"))})
        return sorted(out, key=lambda x: x["created_unix_ms"] or 0, reverse=True)

    # ---- audio
    def write_audio(self, session_id: str, source: str, offset_samples: int, pcm: np.ndarray) -> None:
        _check_source(source)
        p = os.path.join(self._dir(session_id), f"{source}.raw")
        fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o644)
        try:
            os.pwrite(fd, np.asarray(pcm, "<i2").tobytes(), int(offset_samples) * 2)
        finally:
            os.close(fd)

    def audio_spans(self, session_id: str, source: str, spans: list) -> bytes:
        """[(first sample, n samples)] -> their PCM16 back to back; what lies past the end of the recording is silence."""
        _check_source(source)
        with open(os.path.join(self._dir(session_id), f"{source}.raw"), "rb") as f:   # FileNotFoundError: no audio
            return b"".join(os.pread(f.fileno(), 2 * n, 2 * a).ljust(2 * n, b"\0") for a, n in spans)

    def audio_wav(self, session_id: str, source: str) -> bytes:
        _check_source(source)
        p = os.path.join(self._dir(session_id), f"{source}.raw")
        with open(p, "rb") as f:        # FileNotFoundError when there is no audio
            raw = f.read()
        b = io.BytesIO()
        with wave.open(b, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes(raw)
        return b.getvalue()

    def audio_sources(self, session_id: str) -> list:
        return sorted(f[:-4] for f in os.listdir(self._dir(session_id)) if f.endswith(".raw"))

    def purge_audio(self, max_age_days: float = 14) -> int:
        cutoff_ms = (self.now() - max_age_days * 86400) * 1000
        n = 0
        for sid in list(self.dirs):
            try:
                if self.meta(sid).get("created_unix_ms", 0) >= cutoff_ms:
                    continue
                d = self._dir(sid)
            except Exception:
                continue
            for f in os.listdir(d):
                if f.endswith(".raw"):
                    os.remove(os.path.join(d, f)); n += 1
        return n

    # ---- summary
    def save_summary(self, session_id: str, md: str, info: dict) -> None:
        with open(os.path.join(self._dir(session_id), "summary.md"), "w") as f:
            f.write(md)
        self.update_meta(session_id, {"summary": {**info, "created_unix_ms": int(self.now() * 1000)}})

    def summary(self, session_id: str):
        p = os.path.join(self._dir(session_id), "summary.md")
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return f.read()
