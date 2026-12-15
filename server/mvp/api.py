"""HTTP API of the MVP meeting page: past sessions, export, speaker names, audio, summary, busy status.
No authentication: every tailnet member sees every session (user decision 2026-12-11)."""
import json
import re
import time
from typing import Awaitable, Callable

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from server.mvp.store import SessionStore
from server.mvp.summary import _clock, summarize, transcript_for_llm

BUSY_CONNS = 6            # more open connections than this on one worker model = "busy" (about 3 people x 2 streams)
SPEAKER_KEY = re.compile(r"^S[1-9][0-9]{0,2}$")  # S1..S8 per diarizer connection; S9.. after it reconnected
NOTICE_KEYS = ("kind", "source", "from_ms", "to_ms", "from_unix_ms", "to_unix_ms", "at_ms", "at_unix_ms", "gap_ms")


def make_router(store: SessionStore, chat: Callable[..., Awaitable[tuple]], llm_enabled: Callable[[], bool],
                conns: Callable[[], dict]) -> APIRouter:
    r = APIRouter()

    def load(sid):
        try:
            m = store.meta(sid)
        except (KeyError, ValueError):
            return None
        return m

    def nf():
        return JSONResponse({"error": "no such session"}, 404)

    @r.get("/api/sessions")
    def sessions():
        return store.list()

    @r.get("/api/sessions/{sid}")
    def session(sid: str):
        m = load(sid)
        if m is None:
            return nf()
        return {"meta": m, "utterances": store.utterances(sid), "summary": store.summary(sid),
                "audio": store.audio_sources(sid), "gaps": gaps(sid), "notices": notices(sid)}

    def gaps(sid):
        return [{k: g[k] for k in ("source", "from_ms", "to_ms", "from_unix_ms", "to_unix_ms") if k in g}
                for g in store.events(sid, "gap")]

    def notices(sid):
        """Spans the transcript should flag: input_stall (the page got no microphone frames: sleep, locked screen,
        device gone) and diar_break (diarization restarted: later speaker numbers may be the same people)."""
        return [{k: n[k] for k in NOTICE_KEYS if k in n} for n in store.events(sid, "notice")]

    def notice_line(n):
        a, b = n.get("from_unix_ms"), n.get("to_unix_ms")
        at = {"start_unix_ms": a} if a is not None else {"start_ms": n.get("from_ms", 0)}
        secs = round(((b - a) if a is not None and b is not None else n.get("to_ms", 0) - n.get("from_ms", 0)) / 1000)
        if n.get("gap_ms") is not None:     # audio lost, measured on the page's audio clock (wall span may be longer)
            secs = round(n["gap_ms"] / 1000)
        if n.get("kind") == "input_stall":
            return f"[{_clock(at)}] (입력 끊김 {secs}초: 마이크 입력이 들어오지 않음 — 절전·화면 잠금·장치 분리 등)"
        return f"[{_clock(at)}] (화자 구분 끊김 {secs}초: 이후 화자 번호는 앞과 같은 사람인지 확인되지 않음)"

    def transcript_lines(sid, utts, names):
        """One line per utterance, with the recorded gaps (audio lost in a long disconnect) and notices in time order
        (wall clock when known, as the utterances are sorted)."""
        t0 = (load(sid) or {}).get("created_unix_ms") or 0      # stream ms -> about the wall clock, for sorting
        rows = [(u.get("start_unix_ms", t0 + u["start_ms"]), transcript_for_llm([u], names)) for u in utts]
        for g in gaps(sid):
            ref = next((u for u in utts if u.get("source") == g["source"] and u.get("start_unix_ms") is not None), None)
            at = {"start_ms": g["from_ms"]}
            if g.get("from_unix_ms") is not None:
                at["start_unix_ms"] = g["from_unix_ms"]
            elif ref:
                at["start_unix_ms"] = ref["start_unix_ms"] - ref["start_ms"] + g["from_ms"]
            secs = round((g["to_ms"] - g["from_ms"]) / 1000)
            rows.append((at.get("start_unix_ms", t0 + g["from_ms"]),
                         f"[{_clock(at)}] (누락 구간 {secs}초: 연결이 오래 끊겨 받아 적지 못함)"))
        for n in notices(sid):
            # at_unix_ms (input_stall) / from_unix_ms (diar_break) are on the utterances' clock: t0 + stream ms
            rows.append((n.get("at_unix_ms", n.get("from_unix_ms", t0 + n.get("from_ms", 0))), notice_line(n)))
        return "\n".join(t for _, t in sorted(rows, key=lambda r: r[0]))

    @r.get("/api/sessions/{sid}/export")
    def export(sid: str, fmt: str = "txt"):
        m = load(sid)
        if m is None:
            return nf()
        utts, summ = store.utterances(sid), store.summary(sid)
        name = store.dirs[sid]
        if fmt == "json":
            body = json.dumps({"meta": m, "utterances": utts, "summary": summ, "gaps": gaps(sid),
                               "notices": notices(sid)},
                              ensure_ascii=False, indent=1)
            media = "application/json"
        elif fmt in ("txt", "md"):
            lines = transcript_lines(sid, utts, m.get("speakers", {}))
            if fmt == "md":
                when = _clock({"start_unix_ms": m.get("created_unix_ms")})
                body = f"# 회의 기록 {name[:8]} {when}\n\n" + (summ.strip() + "\n\n" if summ else "") + \
                       "## 전사\n\n" + "\n".join(f"- {x}" for x in lines.splitlines()) + "\n"
                media = "text/markdown"
            else:
                body, media = lines + "\n", "text/plain"
        else:
            return JSONResponse({"error": "fmt must be txt, md or json"}, 400)
        return PlainTextResponse(body, media_type=f"{media}; charset=utf-8",
                                 headers={"Content-Disposition": f'attachment; filename="{name}.{fmt}"'})

    @r.put("/api/sessions/{sid}/speakers")
    async def speakers(sid: str, req: Request):
        m = load(sid)
        if m is None:
            return nf()
        body = await req.json()
        if not isinstance(body, dict) or not all(SPEAKER_KEY.match(str(k)) for k in body):
            return JSONResponse({"error": "keys must be S1..S999"}, 400)
        names = dict(m.get("speakers", {}))
        for k, v in body.items():
            v = str(v or "").strip()[:40]
            if v:
                names[k] = v
            else:
                names.pop(k, None)
        return store.update_meta(sid, {"speakers": names})

    @r.get("/api/sessions/{sid}/audio/{source}.wav")
    def audio(sid: str, source: str):
        if load(sid) is None:
            return nf()
        try:
            return Response(store.audio_wav(sid, source), media_type="audio/wav")
        except (FileNotFoundError, ValueError):
            return JSONResponse({"error": "no audio"}, 404)

    @r.post("/api/sessions/{sid}/summary")
    async def summary(sid: str):
        m = load(sid)
        if m is None:
            return nf()
        if not llm_enabled():
            return JSONResponse({"error": "LLM server not configured (STT_LLM_URL)"}, 503)
        text = transcript_for_llm(store.utterances(sid), m.get("speakers", {}))
        if not text.strip():
            return JSONResponse({"error": "empty transcript"}, 400)
        t = time.perf_counter()
        used = {}

        async def call(system, user):
            out, used["model"] = await chat(system, user)
            return out
        try:
            md = await summarize(call, text)
        except Exception as ex:
            return JSONResponse({"error": repr(ex)[:300]}, 502)
        ms = round(1000 * (time.perf_counter() - t))
        store.save_summary(sid, md, {"model": used.get("model"), "ms": ms})
        return {"text": md, "model": used.get("model"), "ms": ms}

    @r.get("/api/mvp/status")
    def status():
        c = {k: v for k, v in conns().items() if v > 0}
        return {"conns": c, "busy": any(v > BUSY_CONNS for v in c.values()), "llm": llm_enabled()}

    return r
