"""Fast talk in meeting sessions (short pauses end long utterances) and the last utterance surviving the stop."""
import asyncio

import websockets

from tests.fakes import continuous_talk, speech_like
from tests.test_ws_session import collect, finals, send_audio

SID = "0123abcd-0000-4000-8000-0000000000ee"


async def test_session_fast_talk_gives_text_before_28s(gateway_url):
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}") as ws:
        await send_audio(ws, continuous_talk(0.4, 6))          # ~24 s, no 0.7 s pause
        msgs = await collect(ws, lambda m: len(finals(m)) >= 2, timeout=6)
    assert len(finals(msgs)) >= 2


async def test_no_session_endpointing_unchanged(gateway_url):
    async with websockets.connect(gateway_url + "?model=fake_asr") as ws:
        await send_audio(ws, continuous_talk(0.4, 6))
        msgs = await collect(ws, lambda m: len(finals(m)) >= 1, timeout=2)
    assert finals(msgs) == []


async def test_done_after_last_final(gateway_url):
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}") as ws:
        await send_audio(ws, speech_like(reps=1)[:16000 * 3])  # still inside the utterance
        await ws.send('{"type": "end"}')
        msgs = await collect(ws, lambda m: any(x["type"] == "done" for x in m), timeout=6)
    kinds = [m["type"] for m in msgs]
    assert "done" in kinds and "final" in kinds
    assert kinds.index("final") < kinds.index("done")


async def test_done_right_away_when_nothing_pending(gateway_url):
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}") as ws:
        await ws.send('{"type": "end"}')
        msgs = await collect(ws, lambda m: any(x["type"] == "done" for x in m), timeout=3)
    assert any(m["type"] == "done" for m in msgs)


async def test_last_final_stored_after_client_leaves(gateway_url, gateway_module, fake_asr):
    fake_asr.final_delay = 2.0                                  # long last utterance: its final comes late
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}") as ws:
        await send_audio(ws, speech_like(reps=1)[:16000 * 3])
        await ws.send('{"type": "end"}')
        await asyncio.sleep(0.3)
    await asyncio.sleep(3.0)
    utts = gateway_module.STORE.utterances(SID)
    assert len(utts) == 1 and utts[0]["text"]
