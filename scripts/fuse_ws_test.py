"""Live-path check of fuse=: replay a RAW stream through the gateway WebSocket at real-time pace and print finals.
usage: fuse_ws_test.py <stream.wav> <model> [fuse_model]"""
import asyncio
import json
import sys
import time

import soundfile as sf
import websockets


async def main():
    wav, model = sys.argv[1], sys.argv[2]
    fuse = sys.argv[3] if len(sys.argv) > 3 else ""
    x, _ = sf.read(wav, dtype="int16")
    url = f"ws://127.0.0.1:8003/ws?model={model}&vad=1" + (f"&fuse={fuse}" if fuse else "")
    async with websockets.connect(url, max_size=None) as w:
        r = json.loads(await w.recv())
        print("ready: fuse =", r.get("fuse"), "| final_mode =", (r.get("params") or {}).get("final_mode"))

        async def rx():
            async for m in w:
                e = json.loads(m)
                if e["type"] == "final":
                    f = e.get("fusion") or {}
                    print(f"  final ({e.get('end_to_final_ms')} ms): {e['text']}")
                    if f:
                        print(f"     fusion applied={f.get('applied')} llm_ms={f.get('llm_ms')} alt={f.get('alt_text')!r} raw={e.get('raw_text')!r}")
        t = asyncio.create_task(rx())
        t0 = time.perf_counter()
        for i in range(0, len(x), 512):
            await w.send(x[i:i + 512].tobytes())
            due = t0 + (i + 512) / 16000 - time.perf_counter()
            if due > 0:
                await asyncio.sleep(due)
        await w.send(json.dumps({"type": "end"}))
        await asyncio.sleep(6)
        t.cancel()


asyncio.run(main())
