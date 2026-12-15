"""Every speaker's probability per 80 ms frame from the running diarization worker, for offline analysis.

  envs/gateway/bin/python scripts/diar_probs.py OUT.npy MEDIA [--url ws://127.0.0.1:8118/ws]

Streams the media (decoded like scripts/stream_client.py: 16 kHz mono PCM16) to the worker in 100 ms chunks as fast as
it takes them, which gives the same probabilities as the live meeting (the worker scores fixed-size chunks of the
stream; the timing of arrival does not change them). Writes a float32 array [frames, speakers], frame k = ms
80k..80k+80 of the media."""
import argparse
import asyncio
import json
import os
import sys

import numpy as np
import websockets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.registry import DIAR  # noqa: E402
from scripts.stream_client import CHUNK, decode  # noqa: E402


async def probs_of(audio, url):
    rows = {}
    async with websockets.connect(url, max_size=None) as ws:
        ready = json.loads(await ws.recv())
        frame_ms = ready["frame_ms"]

        async def reader():
            async for raw in ws:
                m = json.loads(raw)
                if m.get("type") == "spk":
                    i0 = m["from_ms"] // frame_ms
                    for k, p in enumerate(m["probs"]):
                        rows[i0 + k] = p
                elif m.get("type") == "done":
                    return
        task = asyncio.create_task(reader())
        for i in range(0, len(audio), CHUNK):
            await ws.send(audio[i:i + CHUNK].tobytes())
        await ws.send(json.dumps({"type": "end"}))
        await task
    n = max(rows) + 1
    out = np.zeros((n, len(next(iter(rows.values())))), np.float32)
    for i, p in rows.items():
        out[i] = p
    return out, frame_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("media")
    ap.add_argument("--url", default=f"ws://127.0.0.1:{DIAR['port']}/ws")
    a = ap.parse_args()
    p, frame_ms = asyncio.run(probs_of(decode(a.media), a.url))
    np.save(a.out, p)
    print(json.dumps({"out": a.out, "frames": len(p), "frame_ms": frame_ms, "speakers": p.shape[1],
                      "active_speakers": int(((p >= 0.5).sum(0) > 0).sum())}))


if __name__ == "__main__":
    main()
