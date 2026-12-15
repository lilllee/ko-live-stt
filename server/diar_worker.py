"""Streaming speaker diarization worker: NVIDIA Nemotron 3 Diarization (up to 8 speakers) through Transformers 5.27
(runs in envs/diar; NeMo 3.0.0 cannot load this checkpoint).

  envs/diar/bin/python server/diar_worker.py --port 8118          (scripts/svc.sh start diar)

WebSocket /ws  (one connection = one audio stream = its own speaker cache; speaker indices are only stable within it)
  client -> worker  binary PCM16 mono 16 kHz, a CONTINUOUS stream (silence included, not VAD-cut)
                    {"type":"end"}  flush what is left, then {"type":"done"}
  worker -> client  {"type":"ready","frame_ms":80,"max_speakers":8,"latency_ms":1040}
                    {"type":"spk","from_ms","to_ms","probs":[[p1..p8], ...]}   one row per 80 ms frame, contiguous
                    {"type":"done"}
HTTP GET /info

Streaming (model card "low_latency", 1.04 s input buffer): the processor cuts the stream into chunks of 72 mel frames
(720 ms) plus look-ahead; the model scores each chunk's frames (10 ms) and returns the speaker cache that links the
chunks. The 10 ms speaker probabilities are averaged into 80 ms frames (9 per chunk), the frame size the gateway's
SpeakerTimeline uses. The last chunk of a stream (after "end") has no look-ahead and scores every remaining frame;
a stream shorter than the first chunk is scored as one first-and-last chunk.
"""
import argparse
import asyncio
import json
import os
import sys
import threading
import time

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.registry import DIAR  # noqa: E402

SR = 16000
FRAME_MS = 80
SUB = 8                   # 10 ms model frames per 80 ms frame
MODE = "low_latency"

app = FastAPI()
MODEL = None
PROC = None
LOCK = threading.Lock()   # one GPU, one model: chunk steps of all connections run one at a time
STATE = {"loaded": False, "connections": 0, "chunks": 0, "step_ms_last": None}


def load(model_dir: str):
    global MODEL, PROC
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor
    PROC = AutoProcessor.from_pretrained(model_dir)
    PROC.set_streaming_mode(MODE)
    m = AutoModelForAudioFrameClassification.from_pretrained(model_dir)
    MODEL = m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    # the speaker count is the model's output width (config has no field for it); this also warms the GPU up
    warm = DiarStream(MODEL, PROC)
    warm.feed(np.zeros(2 * SR, "<i2").tobytes())     # 2 s: a streaming chunk, then a last chunk with the cache
    rows = [r for msg in warm.push(final=True) for r in msg["probs"]]
    STATE.update(loaded=True, latency_ms=PROC.streaming_latency_ms, max_speakers=len(rows[0]))


class DiarStream:
    """Streaming state of one connection. push() returns the spk messages that became final."""

    def __init__(self, model, proc):
        self.m, self.p = model, proc
        self.audio = np.zeros(0, np.float32)
        self.base = 0             # stream sample index of self.audio[0]
        self.k = 0                # chunks done
        self.cache = None
        self.pending = np.zeros((0, 0), np.float32)   # 10 ms probability rows not yet grouped into 80 ms frames
        self.sent = 0             # 80 ms frames sent
        self.finished = False

    def feed(self, pcm16: bytes):
        if self.finished:         # after "end" the stream is closed: do not buffer audio that is never scored
            return
        x = np.frombuffer(pcm16, "<i2").astype(np.float32) / 32768.0
        self.audio = np.concatenate([self.audio, x])

    def _start(self, k: int) -> int:
        return 0 if k == 0 else self.p.audio_chunk_start(k * self.p.num_mel_frames_per_step)

    def _step(self, final: bool):
        if self.finished:
            return None
        n = self.base + len(self.audio)
        s0 = self._start(self.k)
        need = s0 + (self.p.num_samples_first_audio_chunk if self.k == 0 else self.p.num_samples_per_audio_chunk)
        if need <= n:
            x, last = self.audio[s0 - self.base: need - self.base], False
        elif final and n - s0 >= self.p.feature_extractor.hop_length:
            x, last = self.audio[s0 - self.base:], True       # (less than one 10 ms hop gives no frame to score)
        else:
            if final and n > 0:
                self.finished = True
            return None
        inp = self.p(x, sampling_rate=SR, is_streaming=True, is_first_audio_chunk=self.k == 0,
                     is_last_audio_chunk=last).to(self.m.device, dtype=self.m.dtype)
        with torch.inference_mode():
            out = self.m(**inp, speaker_cache=self.cache)
        self.cache = out.speaker_cache
        probs = out.logits[0].sigmoid().float().cpu().numpy()
        self.k += 1
        self.finished = last
        keep_from = self._start(self.k)
        if keep_from > self.base:
            self.audio = self.audio[keep_from - self.base:]
            self.base = keep_from
        self.pending = probs if self.pending.size == 0 else np.concatenate([self.pending, probs])
        n_full = len(self.pending) // SUB
        rows = [self.pending[i * SUB:(i + 1) * SUB].mean(0) for i in range(n_full)]
        self.pending = self.pending[n_full * SUB:]
        if last and len(self.pending):
            rows.append(self.pending.mean(0))
            self.pending = self.pending[:0]
        if not rows:
            return {"type": "spk", "from_ms": self.sent * FRAME_MS, "to_ms": self.sent * FRAME_MS, "probs": []}
        msg = {"type": "spk", "from_ms": self.sent * FRAME_MS, "to_ms": (self.sent + len(rows)) * FRAME_MS,
               "probs": [[round(float(p), 3) for p in r] for r in rows]}
        self.sent += len(rows)
        return msg

    def push(self, final: bool = False) -> list:
        out = []
        while True:
            with LOCK:
                t = time.perf_counter()
                msg = self._step(final)
                if msg is not None:
                    STATE["chunks"] += 1
                    STATE["step_ms_last"] = round(1000 * (time.perf_counter() - t), 1)
            if msg is None:
                return out
            if msg["probs"]:
                out.append(msg)


@app.get("/info")
def info():
    return {"model": DIAR["name"], "title": DIAR["title"], "mode": MODE, "frame_ms": FRAME_MS, **STATE}


@app.websocket("/ws")
async def ws(w: WebSocket):
    await w.accept()
    STATE["connections"] += 1
    ds = DiarStream(MODEL, PROC)
    await w.send_text(json.dumps({"type": "ready", "frame_ms": FRAME_MS, "max_speakers": STATE.get("max_speakers", 8),
                                  "latency_ms": STATE.get("latency_ms")}))
    try:
        while True:
            m = await w.receive()
            if m["type"] == "websocket.disconnect":
                break
            if m.get("bytes") is not None:
                ds.feed(m["bytes"])
                for msg in await asyncio.to_thread(ds.push, False):
                    await w.send_text(json.dumps(msg))
                continue
            c = json.loads(m.get("text") or "{}")
            if c.get("type") == "end":
                for msg in await asyncio.to_thread(ds.push, True):
                    await w.send_text(json.dumps(msg))
                await w.send_text(json.dumps({"type": "done"}))
    except WebSocketDisconnect:
        pass
    finally:
        STATE["connections"] -= 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=DIAR["port"])
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    t = time.time()
    load(os.path.join(ROOT, DIAR["dir"]))
    print(f"[diar] {DIAR['title']} ready in {time.time() - t:.1f}s, latency {STATE.get('latency_ms')} ms", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", ws_max_size=16 * 2**20)
