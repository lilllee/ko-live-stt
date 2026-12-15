"""Stream any media file to the gateway as one session source, the way the MVP page does (reconnect + resend).

  envs/gateway/bin/python scripts/stream_client.py <media> [--url ws://127.0.0.1:8003/ws] [--model qwen_ko]
      [--source phone] [--session ID] [--diar] [--fuse cohere] [--drop-at SEC] [--speed 1.0] [--save] [--tail 30]

Media is decoded with PyAV to 16 kHz mono (video files work). Audio goes in 100 ms chunks at real time x speed.
--drop-at closes the socket once at that stream second to test reconnection. ResendBuffer / Backoff use the same
constants as server/static/mvp/stream.js. Prints a JSON summary at the end. With --diar it pairs each speaker label
with its final: speech_end_to_label_ms = that utterance's speech end -> final + final -> label (percentiles over the
per-utterance sums), extra_asr_calls = parts the speaker split sent back to the ASR worker, label_split = how labels
were made ("words" / "retx"). n_finals counts split parts; n_original_finals counts the finals as transcribed.
*_list fields keep the raw values so several runs can be pooled before taking percentiles: speech_end_to_final_list
has one value per final as transcribed (a split final counts once), label_delay_list one per speaker label.
Partial display (partial_stats; valid without reconnects, since it maps a stream position to the moment it was sent):
partial_gap_list = time between updates of one utterance, partial_first_list = utterance audio start -> its first
partial, partial_lag_list = age of the newest audio a partial covers when it arrives; late_partials = partials of an
utterance whose final had already arrived. final_integrity checks the worker's utterance numbers of the finals
(missing / duplicate / out of order); end_to_final_list = the gateway's end of utterance -> final (no VAD wait)."""
import collections
import argparse
import asyncio
import json
import statistics
import time
import uuid
from urllib.parse import urlencode

import numpy as np
import websockets

SR = 16000
CHUNK = 1600


class ResendBuffer:
    def __init__(self, max_ms=120000):
        self.max = max_ms * SR // 1000
        self.buf = np.zeros(0, "<i2")
        self.start = 0
        self.gaps = []

    start_ms = property(lambda s: round(s.start * 1000 / SR))
    end_ms = property(lambda s: round((s.start + len(s.buf)) * 1000 / SR))

    def push(self, pcm):
        self.buf = np.concatenate([self.buf, pcm])
        if len(self.buf) > self.max:
            frm = self.start_ms
            n = len(self.buf) - self.max
            self.buf, self.start = self.buf[n:], self.start + n
            self.gaps.append({"from_ms": frm, "to_ms": self.start_ms})

    def commit(self, ms):
        s = round(ms * SR / 1000)
        if s > self.start:
            n = min(s - self.start, len(self.buf))
            self.buf, self.start = self.buf[n:], self.start + n

    def slice(self, from_ms):
        return self.buf[max(0, round(from_ms * SR / 1000) - self.start):]

    def take_gaps(self):
        g, self.gaps = self.gaps, []
        return g


class Backoff:
    def __init__(self, min_ms=500, factor=1.3, max_ms=10000, stable_ms=5000):
        self.min_ms, self.factor, self.max_ms, self.stable_ms = min_ms, factor, max_ms, stable_ms
        self.n, self.opened_at = 0, None

    def next(self):
        d = min(self.max_ms, round(self.min_ms * self.factor ** self.n))
        self.n += 1
        return d

    def opened(self, t):
        self.opened_at = t

    def closed(self, t):
        if self.opened_at is not None and t - self.opened_at >= self.stable_ms:
            self.n = 0
        self.opened_at = None


def decode(path):
    """Any audio/video file -> int16 mono 16 kHz."""
    import av
    out = []
    with av.open(path) as f:
        rs = av.AudioResampler(format="s16", layout="mono", rate=SR)
        for frame in f.decode(audio=0):
            for r in rs.resample(frame):
                out.append(r.to_ndarray().reshape(-1))
        for r in rs.resample(None):
            out.append(r.to_ndarray().reshape(-1))
    return np.concatenate(out).astype("<i2") if out else np.zeros(0, "<i2")


def partial_stats(parts, t_start, speed=1.0) -> dict:
    """parts: (arrival monotonic s, utt, seq, stream_ms, audio_ms, late) per partial received; stream position p ms
    was sent at t_start + p / 1000 / speed. Late partials count only in late_partials."""
    def sent(ms):
        return t_start + ms / 1000 / speed
    gaps, first, lag, last = [], [], [], {}
    for t, u, _q, s_ms, a_ms, late in parts:
        if late or s_ms is None:
            continue
        if u in last:
            gaps.append(round(1000 * (t - last[u]), 1))
        else:
            first.append(round(1000 * (t - sent(s_ms - (a_ms or 0))), 1))
        last[u] = t
        lag.append(round(1000 * (t - sent(s_ms)), 1))
    return {"n_partials": len(parts), "late_partials": sum(1 for p in parts if p[5]), "partial_gap_list": gaps,
            "partial_first_list": first, "partial_lag_list": lag}


def final_integrity(utts) -> dict:
    """utts: the worker's utterance number of each final, in arrival order (one worker connection: 0, 1, 2, ..)."""
    if not utts:
        return {"n": 0, "missing": 0, "duplicates": 0, "inversions": 0}
    return {"n": len(utts), "missing": len(set(range(max(utts) + 1)) - set(utts)), "duplicates": len(utts) - len(set(utts)),
            "inversions": sum(1 for a, b in zip(utts, utts[1:]) if b < a)}


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(q * len(s)))], 1)


async def run(audio, url="ws://127.0.0.1:8003/ws", model="qwen_ko", source="phone", session=None, diar=False,
              fuse=None, drop_at=None, speed=1.0, save=False, tail_s=30.0):
    session = session or str(uuid.uuid4())
    t0 = int(time.time() * 1000)
    params = {"model": model, "session": session, "source": source, "t0_unix_ms": t0, "diar": int(diar),
              "save": int(save)}
    if fuse:
        params["fuse"] = fuse
    buf, back = ResendBuffer(), Backoff()
    finals, labels, events = {}, [], {"revise": 0, "replayed": 0, "dupes": 0}
    pairs, originals, splits, asr_calls = [], set(), collections.Counter(), 0
    orig_e2f = {}                    # utt_id -> speech end -> final of each final as transcribed (before any split)
    reconnects, pos, dropped = 0, 0, False
    last_msg = time.monotonic()
    done = asyncio.Event()           # the server's `done`: every final of this stream is out
    parts, fin_utts, e2f_gw = [], [], []   # partial arrivals, worker utt of each final, gateway end -> final
    t_rt = None                      # when stream position 0 was (would have been) sent at real time

    def pair(m):
        nonlocal asr_calls
        asr_calls += m.get("asr_calls", 0)
        splits[m.get("split")] += 1
        f = finals.get(m["utt_id"], {})
        se2f, f2l = f.get("speech_end_to_final_ms"), m.get("delay_ms")
        if se2f is not None and f2l is not None and not f.get("catchup"):
            pairs.append({"utt_id": m["utt_id"], "speech_end_to_final_ms": se2f, "final_to_label_ms": f2l,
                          "speech_end_to_label_ms": round(se2f + f2l, 1)})

    async def reader(ws):
        nonlocal last_msg
        async for raw in ws:
            m = json.loads(raw)
            last_msg = time.monotonic()
            t = m.get("type")
            if t == "commit":
                buf.commit(m["stream_ms"])
            elif t == "done":
                done.set()
            elif t == "partial":
                u = m.get("utt")
                parts.append((time.monotonic(), u, m.get("seq"), m.get("stream_ms"), m.get("audio_ms"),
                              isinstance(u, int) and u in fin_utts))
            elif t == "final" and m.get("utt_id"):
                if not m.get("replayed") and isinstance(m.get("utt"), int):
                    fin_utts.append(m["utt"])
                    if m.get("end_to_final_ms") is not None and not m.get("catchup"):
                        e2f_gw.append(m["end_to_final_ms"])
                if m.get("replayed"):
                    events["replayed"] += 1
                if m["utt_id"] in finals and not m.get("replayed"):
                    events["dupes"] += 1
                if (m.get("text") or "").strip() or m["utt_id"] in finals:
                    finals[m["utt_id"]] = m
                if (m.get("text") or "").strip() and not m.get("replayed"):     # a replay may be a revised part
                    originals.add(m["utt_id"])
                    if m.get("speech_end_to_final_ms") is not None and not m.get("catchup"):
                        orig_e2f[m["utt_id"]] = m["speech_end_to_final_ms"]
            elif t == "speaker":
                labels.append(m.get("delay_ms"))
                pair(m)
                if m["utt_id"] in finals:
                    finals[m["utt_id"]]["speaker"] = m["speaker"]
            elif t == "revise":
                events["revise"] += 1
                labels.append(m.get("delay_ms"))
                pair(m)
                old = finals.pop(m["utt_id"], {})
                for p in m["parts"]:
                    finals[p["utt_id"]] = {**old, **p}

    while True:
        offset = buf.start_ms if reconnects else 0
        ws = await websockets.connect(f"{url}?{urlencode({**params, 'offset_ms': offset})}", max_size=None)
        back.opened(time.monotonic() * 1000)
        task = asyncio.create_task(reader(ws))
        try:
            pending = buf.slice(offset)
            for i in range(0, len(pending), SR):
                await ws.send(pending[i:i + SR].tobytes())
            t_start, sent0 = time.monotonic(), pos
            if t_rt is None:
                t_rt = t_start - sent0 / SR / speed
            while pos < len(audio):
                if drop_at is not None and not dropped and pos >= drop_at * SR:
                    dropped = True
                    raise ConnectionResetError("drop-at")
                c = audio[pos:pos + CHUNK]
                buf.push(c)
                for g in buf.take_gaps():
                    await ws.send(json.dumps({"type": "gap", **g}))
                await ws.send(c.tobytes())
                pos += len(c)
                lag = (pos - sent0) / SR / speed - (time.monotonic() - t_start)
                if lag > 0:
                    await asyncio.sleep(lag)
            await ws.send(json.dumps({"type": "end"}))
            # wait for `done` (a long last utterance takes seconds), then for its speaker label (quiet for 3 s)
            t_end = time.monotonic() + tail_s
            while time.monotonic() < t_end and not (done.is_set() and time.monotonic() - last_msg >= 3.0):
                await asyncio.sleep(0.1)
            await ws.close()
            task.cancel()
            break
        except (ConnectionResetError, websockets.ConnectionClosed, OSError):
            await ws.close()
            task.cancel()
            back.closed(time.monotonic() * 1000)
            reconnects += 1
            await asyncio.sleep(back.next() / 1000)

    fs = [f for f in finals.values() if (f.get("text") or "").strip()]
    e2f = [f["speech_end_to_final_ms"] for f in fs if f.get("speech_end_to_final_ms") is not None and not f.get("catchup")]
    labels = [x for x in labels if x is not None]
    e2l = [p["speech_end_to_label_ms"] for p in pairs]
    return {"session": session, "n_finals": len(fs), "n_original_finals": len(originals), "n_revise": events["revise"],
            "replayed": events["replayed"], "duplicates_seen": events["dupes"], "reconnects": reconnects,
            "speech_end_to_final_ms": {"p50": pct(e2f, 0.5), "p95": pct(e2f, 0.95)},
            "label_delay_ms": {"p50": pct(labels, 0.5), "p95": pct(labels, 0.95)},
            "speech_end_to_label_ms": {"p50": pct(e2l, 0.5), "p95": pct(e2l, 0.95)},
            "extra_asr_calls": asr_calls, "label_split": dict(splits), "label_pairs": pairs,
            "speech_end_to_final_list": list(orig_e2f.values()), "label_delay_list": labels,
            "end_to_final_list": e2f_gw, "final_utt_list": fin_utts, "final_integrity": final_integrity(fin_utts),
            **partial_stats(parts, t_rt or 0.0, speed),
            "final_texts": [[f.get("start_ms"), f["text"]] for f in sorted(fs, key=lambda f: f.get("start_ms", 0))],
            "text": " ".join(f["text"] for f in sorted(fs, key=lambda f: f.get("start_ms", 0)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("media")
    ap.add_argument("--url", default="ws://127.0.0.1:8003/ws")
    ap.add_argument("--model", default="qwen_ko")
    ap.add_argument("--source", default="phone")
    ap.add_argument("--session")
    ap.add_argument("--diar", action="store_true")
    ap.add_argument("--fuse")
    ap.add_argument("--drop-at", type=float)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--tail", type=float, default=30.0, help="max seconds to wait for the last finals after the end")
    a = ap.parse_args()
    audio = decode(a.media)
    r = asyncio.run(run(audio, a.url, a.model, a.source, a.session, a.diar, a.fuse, a.drop_at, a.speed, a.save, a.tail))
    r["media"], r["audio_s"] = a.media, round(len(audio) / SR, 1)
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
