"""One STT model = one worker process (run inside that model's own venv).

  envs/<model>/bin/python server/worker.py --model nemotron --port 8110

HTTP
  GET  /info         model description, streaming kind, parameters
  GET  /stats        memory (torch peak/reserved, process RSS, system used) and session counters
  GET  /calls[?reset=1]  per model call: kind (partial/final/offline), audio_s, wait_ms (queue for the GPU lock),
                     run_ms — engines that record it (cohere), else "calls": null
  POST /transcribe   body = raw PCM16 mono 16 kHz  -> offline transcription {"text", "infer_s", "audio_s", "rtf"}

WebSocket /ws[?det=1]
  client -> worker   binary frames : PCM16 mono 16 kHz, any size
                     {"type":"end"}   : end of utterance -> flush buffer, emit final, start a new utterance
                     {"type":"reset"} : drop the current utterance without a final
  worker -> client   {"type":"ready", ...model info}
                     {"type":"partial","utt":k,"seq":q,"text":..,"audio_ms":..[,"stable":n]}   audio_ms = audio position this text covers; stable = confirmed chars; seq = 1, 2, .. within utterance k
                     {"type":"final","utt":k,"text":..,"audio_ms":..,"finalize_ms":..,"compute_ms":..,"rtf":..[,"words":..]}
                                      words = [[token, start_ms, end_ms], ...] one per whitespace token of text, times
                                      from the start of the utterance's audio (None = not timed); engines that time words
                     {"type":"error","message":..}

Weights are loaded once at start-up and shared; every connection (and every utterance) gets its own Session.
Bind address is 127.0.0.1 only: the gateway is the single entry point.
"""
import argparse
import asyncio
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import psutil  # noqa: E402
import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect  # noqa: E402

from common.registry import MODELS, make_engine  # noqa: E402
from engines.base import SR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(MODELS))
ap.add_argument("--port", type=int, default=0)
ap.add_argument("--host", default="127.0.0.1")
args = ap.parse_args()

spec = MODELS[args.model]
engine = None
STATE = {"loaded": False, "load_s": None, "warmup_s": None, "sessions_open": 0, "sessions_total": 0, "utterances": 0}
app = FastAPI()


def load():
    global engine
    t = time.time()
    engine = make_engine(args.model)
    engine.load(os.path.join(ROOT, spec["dir"]))
    STATE["load_s"] = round(time.time() - t, 2)
    wav = os.path.join(ROOT, "common", "warmup_ko.npy")
    audio = np.load(wav) if os.path.exists(wav) else (np.random.randn(SR * 4) * 0.01).astype(np.float32)
    t = time.time()
    engine.warmup(audio)
    STATE["warmup_s"] = round(time.time() - t, 2)
    torch.cuda.reset_peak_memory_stats()
    STATE["loaded"] = True
    print(f"[{args.model}] ready: load {STATE['load_s']}s warmup {STATE['warmup_s']}s", flush=True)


def info():
    return {"model": args.model, "title": engine.title, "native_streaming": engine.native_streaming,
            "supports_terms": engine.supports_terms,
            "streaming_kind": engine.streaming_kind, "params": engine.params, "sample_rate": SR, **STATE}


@app.get("/info")
def _info():
    return info()


@app.get("/stats")
def _stats():
    p = psutil.Process()
    vm = psutil.virtual_memory()
    return {"model": args.model, "pid": p.pid,
            "torch_allocated_gb": round(torch.cuda.memory_allocated() / 2**30, 3),
            "torch_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "torch_reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 3),
            "process_rss_gb": round(p.memory_info().rss / 2**30, 3),
            "system_used_gb": round((vm.total - vm.available) / 2**30, 3),
            "system_total_gb": round(vm.total / 2**30, 3), **STATE}


@app.post("/reset_peak")
def _reset_peak():
    torch.cuda.reset_peak_memory_stats()
    return {"ok": True}


@app.get("/calls")
def _calls(reset: int = 0):
    """Per model call timing (engines/calls.py) for engines that record it; reset=1 empties the log after reading."""
    log = getattr(engine, "calls", None)
    return {"model": args.model, "calls": log.take(reset=bool(reset)) if log is not None else None}


@app.post("/transcribe")
async def _transcribe(req: Request):
    audio = np.frombuffer(await req.body(), "<i2").astype(np.float32) / 32768.0
    terms = [t.strip() for t in (req.query_params.get("terms") or "").split(",") if t.strip()][:100]
    text, dt = await asyncio.to_thread(engine.timed_transcribe, audio, terms or None)
    return {"model": args.model, "text": text, "infer_s": round(dt, 4), "audio_s": round(len(audio) / SR, 3),
            "rtf": round(dt / max(len(audio) / SR, 1e-6), 4)}


@app.websocket("/ws")
async def _ws(ws: WebSocket):
    await ws.accept()
    det = ws.query_params.get("det") == "1"
    STATE["sessions_open"] += 1
    STATE["sessions_total"] += 1
    await ws.send_text(json.dumps({"type": "ready", **info()}))
    sess, utt, fed, compute, alive, pseq = None, 0, 0, 0.0, True, 0
    terms = None                   # vocabulary hints for this connection ({"type":"terms","terms":[...]})
    lock = asyncio.Lock()          # serialises step()/finish() of this connection

    def ended(s):
        """Before taking the lock for the final / reset / close: the engine may drop s's waiting partial (STT_SCHED
        fresh/adapt), so the final does not wait behind its own utterance's partial."""
        if s is not None and hasattr(s, "end_requested"):
            s.end_requested()

    async def pump():
        nonlocal compute, pseq
        while alive:
            await asyncio.sleep(0.02)
            if sess is None:
                continue
            async with lock:
                s = sess
                if s is None:
                    continue
                t = time.perf_counter()
                try:
                    r = await asyncio.to_thread(s.step)
                except Exception as ex:
                    await ws.send_text(json.dumps({"type": "error", "message": repr(ex)}))
                    continue
                if r:
                    compute += time.perf_counter() - t
                    pseq += 1
                    msg = {"type": "partial", "utt": utt, "seq": pseq, "text": r[0], "audio_ms": r[1]}
                    if len(r) > 2:
                        msg["stable"] = r[2]            # chars of text confirmed (LocalAgreement); the rest is tentative
                    await ws.send_text(json.dumps(msg, ensure_ascii=False))

    task = asyncio.create_task(pump())
    try:
        while True:
            m = await ws.receive()
            if m["type"] == "websocket.disconnect":
                break
            if m.get("bytes") is not None:
                pcm = np.frombuffer(m["bytes"], "<i2").astype(np.float32) / 32768.0
                if sess is None:
                    sess, fed, compute = engine.new_session(det=det), 0, 0.0
                    if terms:
                        sess.set_terms(terms)
                sess.feed(pcm)
                fed += len(pcm)
                continue
            c = json.loads(m.get("text") or "{}")
            if c.get("type") == "terms":
                terms = [str(t).strip() for t in (c.get("terms") or []) if str(t).strip()][:100] or None
                if sess is not None:
                    sess.set_terms(terms)
            elif c.get("type") == "reset":
                ended(sess)
                async with lock:
                    if sess:
                        sess.close()
                    sess = None
            elif c.get("type") == "end":
                ended(sess)
                async with lock:
                    s, sess = sess, None
                    text, t0 = "", time.perf_counter()
                    if s is not None:
                        if det:                      # deterministic runs: finish every pending interval first
                            while await asyncio.to_thread(s.step):
                                pass
                        try:
                            text = await asyncio.to_thread(s.finish)
                        except Exception as ex:
                            await ws.send_text(json.dumps({"type": "error", "message": repr(ex)}))
                    fin = time.perf_counter() - t0
                    a = fed / SR
                    if s is not None and hasattr(s, "compute_s"):     # native streaming: decoder thread time
                        compute = s.compute_s - fin
                    STATE["utterances"] += 1
                    msg = {"type": "final", "utt": utt, "text": text, "audio_ms": int(1000 * a),
                           "finalize_ms": round(1000 * fin, 1), "compute_ms": round(1000 * (compute + fin), 1),
                           "rtf": round((compute + fin) / max(a, 1e-6), 4)}
                    words = getattr(s, "words", None) if s is not None else None
                    if words is not None:
                        msg["words"] = words
                    await ws.send_text(json.dumps(msg, ensure_ascii=False))
                    utt, pseq = utt + 1, 0
    except WebSocketDisconnect:
        pass
    finally:
        alive = False
        ended(sess)
        task.cancel()
        if sess:
            sess.close()
        STATE["sessions_open"] -= 1


if __name__ == "__main__":
    load()
    uvicorn.run(app, host=args.host, port=args.port or spec["port"], log_level="warning", ws_max_size=16 * 2**20)
