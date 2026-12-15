import json

import numpy as np
import websockets

from tests.fakes import free_port, start_fake_asr


async def test_fake_asr_final():
    port = free_port()
    srv = start_fake_asr(port)
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws") as ws:
            assert json.loads(await ws.recv())["type"] == "ready"
            await ws.send(np.zeros(16000, "<i2").tobytes())
            await ws.send(json.dumps({"type": "end"}))
            m = json.loads(await ws.recv())
            assert m["type"] == "final" and m["text"] == "u0 1000ms"
    finally:
        srv.stop()
