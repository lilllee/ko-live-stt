"""Fake model workers for tests: same wire protocol as server/worker.py and server/diar_worker.py, no models.

Each fake is a FastAPI app served by uvicorn in a background thread, so (like the real workers) one port carries
both the WebSocket and the HTTP endpoints."""
import asyncio
import json
import socket
import threading
import time
from typing import Callable, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect

SR = 16000


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class FakeServer:
    def __init__(self, app: FastAPI, port: int):
        self.port = port
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                                    ws_max_size=16 * 2**20))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        for _ in range(200):
            if self.server.started:
                break
            time.sleep(0.02)

    def stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=5)


def start_fake_asr(port: int) -> FakeServer:
    """`srv.transcribe_delay` (s) makes /transcribe slow and one-at-a-time, like the real shared GPU worker.
    `srv.final_words` adds that many words to each final (a long utterance that can be cut into many speaker parts).
    `srv.word_times` makes finals carry "words" like Cohere's: its tokens spread evenly over the utterance's audio.
    `srv.transcribe_calls` counts /transcribe requests.
    `srv.partial_seqs` (list of ints) sends partials of the utterance with those seq numbers just before its final;
    `srv.late_partial` sends one more partial of the utterance right after its final (a stale result arriving late)."""
    app = FastAPI()
    lock = asyncio.Lock()

    @app.get("/info")
    def info():
        return {"title": "fake"}

    @app.post("/transcribe")
    async def transcribe(req: Request):
        n = len(await req.body()) // 2
        srv.transcribe_calls += 1
        if srv.transcribe_delay:
            async with lock:
                await asyncio.sleep(srv.transcribe_delay)
        return {"text": f"part {1000 * n // SR}ms", "infer_s": 0.001, "audio_s": n / SR, "rtf": 0.01}

    @app.websocket("/ws")
    async def ws(w: WebSocket):
        await w.accept()
        await w.send_text(json.dumps({"type": "ready", "title": "fake", "native_streaming": False,
                                      "supports_terms": False, "streaming_kind": "fake", "params": {}}))
        k, n = 0, 0
        try:
            while True:
                m = await w.receive()
                if m["type"] == "websocket.disconnect":
                    break
                if m.get("bytes") is not None:
                    n += len(m["bytes"]) // 2
                    continue
                c = json.loads(m.get("text") or "{}")
                if c.get("type") == "end":
                    ms = 1000 * n // SR
                    for q in srv.partial_seqs:
                        await w.send_text(json.dumps({"type": "partial", "utt": k, "seq": q, "text": f"p{k}.{q}",
                                                      "audio_ms": ms}))
                    text = f"u{k} {ms}ms" + "".join(f" w{i}" for i in range(srv.final_words))
                    fin = {"type": "final", "utt": k, "text": text, "audio_ms": ms,
                           "finalize_ms": 1, "compute_ms": 1, "rtf": 0.01}
                    if srv.word_times:
                        toks = text.split()
                        fin["words"] = [[t, i * ms // len(toks), (i + 1) * ms // len(toks)] for i, t in enumerate(toks)]
                    msg = json.dumps(fin)
                    if srv.final_delay:                       # a slow final (busy GPU), audio keeps flowing meanwhile
                        async def later(msg=msg):
                            await asyncio.sleep(srv.final_delay)
                            await w.send_text(msg)
                        asyncio.create_task(later())
                    else:
                        await w.send_text(msg)
                    if srv.late_partial:
                        await w.send_text(json.dumps({"type": "partial", "utt": k, "seq": 99, "text": f"late{k}",
                                                      "audio_ms": ms}))
                    k, n = k + 1, 0
                elif c.get("type") == "reset":
                    n = 0
        except WebSocketDisconnect:
            pass

    srv = FakeServer(app, port)
    srv.transcribe_delay = 0.0
    srv.final_delay = 0.0
    srv.final_words = 0
    srv.word_times = False
    srv.transcribe_calls = 0
    srv.partial_seqs = []
    srv.late_partial = False
    return srv


def start_fake_diar(port: int, schedule: Callable[[int], Optional[int]], frame_ms: int = 80,
                    emit_ms: int = 320) -> FakeServer:
    """Every `emit_ms` of received audio, sends one spk message whose frames are one-hot on schedule(frame_start_ms).
    srv.stats["kill"] = True closes the open connection at its next audio message (a worker crash / network drop)."""
    app = FastAPI()
    stats = {"received_samples": 0, "connections": 0}

    @app.get("/info")
    def info():
        return {"title": "fake diar"}

    @app.websocket("/ws")
    async def ws(w: WebSocket):
        await w.accept()
        stats["connections"] += 1
        await w.send_text(json.dumps({"type": "ready", "frame_ms": frame_ms, "max_speakers": 4, "latency_ms": 0}))
        got, sent_ms = 0, 0
        try:
            while True:
                m = await w.receive()
                if m["type"] == "websocket.disconnect":
                    break
                if m.get("bytes") is None:
                    continue
                if stats.get("kill"):
                    stats["kill"] = False
                    await w.close()
                    break
                n = len(m["bytes"]) // 2
                got += n
                stats["received_samples"] += n
                have_ms = 1000 * got // SR
                while have_ms - sent_ms >= emit_ms:
                    probs = []
                    for f in range(emit_ms // frame_ms):
                        spk = schedule(sent_ms + f * frame_ms)
                        p = [0.0] * 4
                        if spk is not None:
                            p[spk] = 1.0
                        probs.append(p)
                    await w.send_text(json.dumps({"type": "spk", "from_ms": sent_ms, "to_ms": sent_ms + emit_ms,
                                                  "probs": probs}))
                    sent_ms += emit_ms
        except WebSocketDisconnect:
            pass

    srv = FakeServer(app, port)
    srv.stats = stats
    return srv


def speech_like(seconds_speech=3.0, seconds_silence=1.5, reps=2) -> np.ndarray:
    """Real Korean speech from common/warmup_ko.npy (float32 16 kHz; speech starts at 2.0 s) as int16, `reps` times
    with silence between."""
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sp = np.load(os.path.join(root, "common", "warmup_ko.npy")).astype(np.float32)[2 * SR:]
    sp = sp[:int(SR * seconds_speech)]
    peak = float(np.abs(sp).max()) or 1.0
    sp = (sp / peak * 0.3 * 32767).astype("<i2")
    sil = np.zeros(int(SR * seconds_silence), "<i2")
    parts = [sil]
    for _ in range(reps):
        parts += [sp, sil]
    return np.concatenate(parts)


def continuous_talk(gap_s=0.4, n=10) -> np.ndarray:
    """Talk-show-like speech: the voiced part of common/warmup_ko.npy (3.65 s) repeated n times with only `gap_s` of
    silence between, as int16. With gap_s < 0.7 the default endpointer never ends an utterance before 28 s."""
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sp = np.load(os.path.join(root, "common", "warmup_ko.npy")).astype(np.float32)[int(2.35 * SR):]
    sp = (sp / (float(np.abs(sp).max()) or 1.0) * 0.3 * 32767).astype("<i2")
    gap = np.zeros(int(SR * gap_s), "<i2")
    return np.concatenate([x for _ in range(n) for x in (sp, gap)])
