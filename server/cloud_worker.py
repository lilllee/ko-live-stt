"""Cloud STT worker for the phase-4 web test: speaks the worker protocol of server/worker.py, but the audio goes to
Deepgram (nova-3) or AssemblyAI (STT-3.7 realtime) over a WebSocket. THE MICROPHONE AUDIO LEAVES THE MACHINE.

  STT_CLOUD_TEST=1 envs/gateway/bin/python server/cloud_worker.py --model cloud_dg|cloud_aai

Only runs when STT_CLOUD_TEST=1 (common/registry.CLOUD_MODELS); keys come from the .env next to the project
(DEEPGRAM / ASSEMBLY) and are never logged. One cloud connection per gateway connection, opened on the first audio
frame and reopened if it drops. The gateway still decides where an utterance ends (its VAD): on {"type":"end"} the worker
sends the provider's flush message (Deepgram Finalize / AssemblyAI ForceEndpoint), waits for the flushed result and emits
one {"type":"final"} whose text is the concatenation of the provider's finals for that utterance and whose words are
timed from the utterance's own start (so the gateway can split by speaker without re-transcribing). Partials carry the
finals so far plus the current interim text. Deepgram is called with mip_opt_out=true. No /transcribe: the gateway falls
back to word timing only, never to re-transcription, for these models.
"""
import argparse
import asyncio
import json
import os
import sys
import time
from urllib.parse import urlencode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common.registry import CLOUD_MODELS  # noqa: E402
from scripts.cloud_ref import ENV_FILE, assembly_event, deepgram_event, load_env  # noqa: E402

SR = 16000
FLUSH_TIMEOUT_S = 3.0


def info_for(name, loaded, sessions_open=0, sessions_total=0, utterances=0):
    m = CLOUD_MODELS[name]
    return {"model": name, "title": m["title"], "native_streaming": True, "supports_terms": False, "cloud": True,
            "streaming_kind": "외부 API 스트리밍 — 마이크 음성이 장비 밖으로 전송됩니다 (시험용)",
            "params": {"provider": m["provider"], "language": "ko",
                       "model": "nova-3" if m["provider"] == "deepgram" else "assemblyai-stt-3-7-realtime"},
            "sample_rate": SR, "loaded": loaded, "sessions_open": sessions_open, "sessions_total": sessions_total,
            "utterances": utterances}


class Utterance:
    """Provider events of one utterance -> partial texts and the final with words timed from the utterance start.
    stream_start_ms = position of the utterance's first sample in the cloud stream (the provider's clock)."""

    def __init__(self, to_event, stream_start_ms):
        self.to_event, self.t0 = to_event, stream_start_ms
        self.finals, self.interim, self.done = [], "", False

    def on(self, msg):
        """-> ("partial", text) | ("final", text) | None. A final means the flush for this utterance has arrived
        (Deepgram from_finalize / AssemblyAI end_of_turn + formatted)."""
        ev = self.to_event(msg, 0.0)
        flushed = (msg.get("type") == "Results" and msg.get("from_finalize")) or \
                  (msg.get("type") == "Turn" and msg.get("end_of_turn") and msg.get("turn_is_formatted"))
        if ev is None and not flushed:
            return None
        if ev is not None:
            if ev["kind"] == "final":
                self.finals.append(ev)
                self.interim = ""
            else:
                self.interim = ev["text"]
        if flushed:
            self.done = True
            return "final", self.text()
        return "partial", self.text()

    def text(self):
        return " ".join(t for t in [e["text"] for e in self.finals] + [self.interim] if t)

    def result(self):
        """(text, words or None): words = [[token, start_ms, end_ms]] one per whitespace token of text, times from
        the utterance start; None when the provider's tokens do not line up with its formatted text."""
        text = " ".join(e["text"] for e in self.finals if e["text"])
        toks = text.split()
        words = [w for e in self.finals for w in e["words"]]
        if not toks or len(words) != len(toks):
            return text, None
        return text, [[tok, max(0, w["start_ms"] - self.t0), max(0, w["end_ms"] - self.t0)] for tok, w in zip(toks, words)]


def _dg_event(msg, t):
    """Deepgram event whose text is built from punctuated_word, so tokens and timed words line up one to one."""
    ev = deepgram_event(msg, t)
    if ev is None:
        return None
    alt = msg["channel"]["alternatives"][0]
    pw = [w.get("punctuated_word") or w.get("word", "") for w in alt.get("words") or []]
    if pw and ev["kind"] == "final":
        ev["text"] = " ".join(pw)
    return ev


def provider_setup(provider, key, diarize=False):
    if provider == "deepgram":
        q = {"model": "nova-3", "language": "ko", "encoding": "linear16", "sample_rate": SR, "channels": 1,
             "interim_results": "true", "smart_format": "true", "punctuate": "true", "mip_opt_out": "true"}
        if diarize:
            q["diarize"] = "true"
        return ("wss://api.deepgram.com/v1/listen?" + urlencode(q), {"Authorization": f"Token {key}"},
                {"type": "Finalize"}, {"type": "CloseStream"}, _dg_event)
    q = {"sample_rate": SR, "encoding": "pcm_s16le", "speech_model": "assemblyai-stt-3-7-realtime",
         "language_codes": "ko", "format_turns": "true"}
    if diarize:
        q["speaker_labels"] = "true"
    return ("wss://streaming.assemblyai.com/v3/ws?" + urlencode(q), {"Authorization": key},
            {"type": "ForceEndpoint"}, {"type": "Terminate"}, assembly_event)


# ---- server

def build_app(name: str, key: str):
    import uvicorn  # noqa: F401  (import check)
    import websockets
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect

    spec = CLOUD_MODELS[name]
    url, headers, flush_msg, close_msg, to_event = provider_setup(spec["provider"], key)
    STATE = {"sessions_open": 0, "sessions_total": 0, "utterances": 0}
    app = FastAPI()

    @app.get("/info")
    def _info():
        return info_for(name, True, **STATE)

    @app.get("/stats")
    def _stats():
        return {"model": name, "cloud": True, **STATE}

    @app.get("/calls")
    def _calls(reset: int = 0):
        return {"model": name, "calls": None}

    @app.websocket("/ws")
    async def _ws(ws: WebSocket):
        await ws.accept()
        STATE["sessions_open"] += 1
        STATE["sessions_total"] += 1
        await ws.send_text(json.dumps({"type": "ready", **info_for(name, True, **STATE)}, ensure_ascii=False))
        up = None                    # cloud socket
        reader = None
        fed = 0                      # samples sent to the cloud on this connection (its clock)
        utt_n, pseq = 0, 0
        cur = None                   # Utterance in progress
        flushed = asyncio.Event()

        async def send(obj):
            try:
                await ws.send_text(json.dumps(obj, ensure_ascii=False))
            except Exception:
                pass

        async def read_loop(sock):
            nonlocal pseq
            try:
                async for m in sock:
                    msg = json.loads(m)
                    if msg.get("type") == "Error" or "error" in msg:
                        await send({"type": "error", "message": f"{spec['provider']}: {msg}"[:300]})
                        continue
                    if cur is None:
                        continue                                  # late message after a flush: nothing to attach it to
                    r = cur.on(msg)
                    if r is None:
                        continue
                    kind, text = r
                    if kind == "final":
                        flushed.set()
                    elif text:
                        pseq += 1
                        await send({"type": "partial", "utt": utt_n, "seq": pseq, "text": text,
                                    "audio_ms": int(1000 * (fed - cur_start) / SR)})
            except Exception as ex:
                await send({"type": "error", "message": f"{spec['provider']} 연결 끊김: {ex!r}"[:300]})

        async def ensure_up():
            nonlocal up, reader, fed
            if up is not None and reader is not None and not reader.done():
                return
            if up is not None:
                try:
                    await up.close()
                except Exception:
                    pass
            fed = 0                                               # a new cloud stream starts its clock at 0
            up = await websockets.connect(url, additional_headers=headers, max_size=None, ping_interval=20)
            reader = asyncio.create_task(read_loop(up))

        cur_start = 0
        try:
            while True:
                m = await ws.receive()
                if m["type"] == "websocket.disconnect":
                    break
                if m.get("bytes") is not None:
                    try:
                        await ensure_up()
                    except Exception as ex:
                        await send({"type": "error", "message": f"{spec['provider']} 연결 실패: {ex!r}"[:300]})
                        continue
                    if cur is None:
                        cur, cur_start, pseq = Utterance(to_event, int(1000 * fed / SR)), fed, 0
                        flushed.clear()
                    await up.send(m["bytes"])
                    fed += len(m["bytes"]) // 2
                    continue
                c = json.loads(m.get("text") or "{}")
                if c.get("type") == "reset":
                    cur = None
                elif c.get("type") == "end":
                    t0 = time.perf_counter()
                    text, words = "", None
                    if cur is not None and up is not None:
                        try:
                            await up.send(json.dumps(flush_msg))
                            await asyncio.wait_for(flushed.wait(), FLUSH_TIMEOUT_S)
                        except asyncio.TimeoutError:
                            pass                                  # use what arrived
                        except Exception as ex:
                            await send({"type": "error", "message": f"{spec['provider']} flush 실패: {ex!r}"[:300]})
                        text, words = cur.result()
                    a = (fed - cur_start) / SR if cur is not None else 0.0
                    cur = None
                    STATE["utterances"] += 1
                    fin = time.perf_counter() - t0
                    msg = {"type": "final", "utt": utt_n, "text": text, "audio_ms": int(1000 * a),
                           "finalize_ms": round(1000 * fin, 1), "compute_ms": round(1000 * fin, 1),
                           "rtf": round(fin / max(a, 1e-6), 4)}
                    if words is not None:
                        msg["words"] = words
                    await send(msg)
                    utt_n, pseq = utt_n + 1, 0
        except WebSocketDisconnect:
            pass
        finally:
            STATE["sessions_open"] -= 1
            if up is not None:
                try:
                    await up.send(json.dumps(close_msg))
                    await asyncio.wait_for(up.close(), 5)
                except Exception:
                    pass
            if reader is not None:
                reader.cancel()

    return app


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(CLOUD_MODELS))
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--env", default=ENV_FILE)
    args = ap.parse_args()
    if os.environ.get("STT_CLOUD_TEST") != "1":
        sys.exit("refusing to start: STT_CLOUD_TEST=1 is required (microphone audio would leave the machine)")
    keys = load_env(args.env)
    key = keys[{"deepgram": "DEEPGRAM", "assembly": "ASSEMBLY"}[CLOUD_MODELS[args.model]["provider"]]]
    print(f"[{args.model}] cloud test worker: audio goes to {CLOUD_MODELS[args.model]['provider']}", flush=True)
    uvicorn.run(build_app(args.model, key), host="127.0.0.1", port=args.port or CLOUD_MODELS[args.model]["port"],
                log_level="warning", ws_max_size=16 * 2**20)


if __name__ == "__main__":
    main()
