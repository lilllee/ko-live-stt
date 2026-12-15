"""Real diarization worker (Nemotron 3 Diarization) (scripts/svc.sh start diar). Run: pytest -m live tests/test_diar_worker_live.py"""
import asyncio
import json
import os
from collections import Counter

import numpy as np
import pytest
import soundfile as sf
import websockets

from common.registry import DIAR

pytestmark = pytest.mark.live
SR = 16000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MALE = os.path.join(ROOT, "data", "fleurs_dev", "dev", "4623500911663812220.wav")
FEMALE = os.path.join(ROOT, "data", "fleurs_dev", "dev", "17494013275205968387.wav")


def clip(path, sec=4.0):
    """FLEURS files are float WAVs (quiet); read as float and bring the peak to 0.3 full scale."""
    x, sr = sf.read(path, dtype="float32")
    assert sr == SR
    x = x[SR // 2: SR // 2 + int(SR * sec)]
    return (x / (np.abs(x).max() + 1e-9) * 0.3 * 32767).astype("<i2")


def two_speakers():
    a, b = clip(MALE), clip(FEMALE)
    return np.concatenate([a, b, a]).astype("<i2")


async def run(audio, piece=1600):
    frames = []
    async with websockets.connect(f"ws://127.0.0.1:{DIAR['port']}/ws", max_size=None) as ws:
        ready = json.loads(await ws.recv())
        assert ready["type"] == "ready" and ready["frame_ms"] == 80 and ready["max_speakers"] == 8
        for i in range(0, len(audio), piece):
            await ws.send(audio[i:i + piece].tobytes())
        await ws.send(json.dumps({"type": "end"}))
        while True:
            m = json.loads(await asyncio.wait_for(ws.recv(), 30))
            if m["type"] == "spk":
                frames.append(m)
            elif m["type"] == "done":
                break
    return frames


def majority(frames, a_ms, b_ms):
    c = Counter()
    for m in frames:
        for k, p in enumerate(m["probs"]):
            t = m["from_ms"] + 80 * k
            if a_ms <= t < b_ms and max(p) >= 0.5:
                c[int(np.argmax(p))] += 1
    return c.most_common(1)[0][0] if c else None


async def test_two_speaker_file():
    audio = two_speakers()
    frames = await run(audio)
    froms = [m["from_ms"] for m in frames]
    assert froms == sorted(froms) and all(a["to_ms"] == b["from_ms"] for a, b in zip(frames, frames[1:]))
    assert abs(frames[-1]["to_ms"] - 1000 * len(audio) / SR) <= 500
    s1, s2, s3 = majority(frames, 0, 4000), majority(frames, 4000, 8000), majority(frames, 8000, 12000)
    assert s1 is not None and s2 is not None
    assert s1 != s2 and s3 == s1


async def test_piece_size_does_not_change_labels():
    """The worker's chunking is its own: how the client slices the stream must not change the result."""
    audio = two_speakers()
    a, b = await run(audio, 1600), await run(audio, 7777)
    pa = [p for m in a for p in m["probs"]]
    pb = [p for m in b for p in m["probs"]]
    assert len(pa) == len(pb)
    assert all(len(r) == 8 for r in pa)
    assert max(abs(x - y) for ra, rb in zip(pa, pb) for x, y in zip(ra, rb)) < 0.02


async def test_tiny_stream_then_end_still_answers_done():
    """A few ms of audio (< one 10 ms feature hop) then "end": no frames, but the connection must answer done."""
    async with websockets.connect(f"ws://127.0.0.1:{DIAR['port']}/ws", max_size=None) as ws:
        json.loads(await ws.recv())
        await ws.send(np.zeros(100, "<i2").tobytes())
        await ws.send(json.dumps({"type": "end"}))
        m = json.loads(await asyncio.wait_for(ws.recv(), 10))
        assert m["type"] == "done"
