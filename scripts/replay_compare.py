"""Replay a saved RAW stream through the gateway WebSocket with old vs new gate settings and print the finals."""
import asyncio
import json
import sys

import soundfile as sf
import websockets

MODEL = sys.argv[1] if len(sys.argv) > 1 else "cohere"
WAV = sys.argv[2] if len(sys.argv) > 2 else "results/recordings/20261210_203700_qwen_ko_stream.wav"
CASES = [("OLD (gain 30, no gate/guard)", "&max_gain=30&floor_db=-120&min_utt_db=-200&gate=0&guard=0"),
         ("NEW defaults", "")]


async def run(extra):
    x, _ = sf.read(WAV, dtype="int16")
    finals = []
    url = f"ws://127.0.0.1:8003/ws?model={MODEL}&vad=1&det=1" + extra
    async with websockets.connect(url, max_size=None) as w:
        await w.recv()

        async def rx():
            async for m in w:
                e = json.loads(m)
                if e["type"] == "final":
                    finals.append(e)
        t = asyncio.create_task(rx())
        for i in range(0, len(x), 512):
            await w.send(x[i:i + 512].tobytes())
        await w.send(json.dumps({"type": "end"}))
        await asyncio.sleep(float(sys.argv[3]) if len(sys.argv) > 3 else 15)
        t.cancel()
    return finals


for label, extra in CASES:
    fs = asyncio.run(run(extra))
    print("=====", MODEL, label, "| finals:", len(fs), "| shown (non-empty):", sum(1 for f in fs if f["text"].strip()))
    for f in fs:
        if f.get("dropped"):
            tag = "DROP " + f["dropped"]
        elif f.get("guard"):
            tag = "GUARD " + ",".join(f["guard"])
        else:
            tag = ""
        raw = f"  <raw: {f['raw_text'][:50]}>" if f.get("raw_text") else ""
        print(f"  {f.get('audio_ms', 0) / 1000:5.1f}s voiced={f.get('voiced_ms')} {tag:32s} | {f['text'][:80]}{raw}")
