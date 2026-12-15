"""Tests for the final-review findings (2026-12-11): C1 commit before final, I1 diar clock after restart/long hole,
I2 gaps recorded, I3 setup failure leaks, I4 dedup losing new speech."""
import asyncio
import json

import numpy as np
import websockets
from fastapi.testclient import TestClient

from tests.fakes import SR, free_port, speech_like, start_fake_diar
from tests.test_ws_session import collect, send_audio

SID = "0123abcd-0000-4000-8000-0000000000ee"


async def test_no_commit_past_a_pending_final(gateway_url, fake_asr):
    """C1: while an utterance waits for its final, commits must not pass its start (else a drop loses it)."""
    fake_asr.final_delay = 1.5
    audio = np.concatenate([speech_like(reps=1), np.zeros(SR * 2, "<i2")])
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&source=mic") as ws:
        await send_audio(ws, audio, paced=True)
        msgs = await collect(ws, lambda m: any(x["type"] == "final" for x in m), timeout=6)
    final = next(m for m in msgs if m["type"] == "final")
    before = [m["stream_ms"] for m in msgs[:msgs.index(final)] if m["type"] == "commit"]
    assert before and max(before) <= final["start_ms"]


async def test_utterance_survives_drop_while_final_pending(gateway_url, gateway_module, fake_asr):
    """C1 end to end: drop right after speech end (final still pending), resume at the last commit → stored."""
    fake_asr.final_delay = 1.5
    audio = np.concatenate([speech_like(reps=1), np.zeros(SR * 2, "<i2")])
    commit = 0
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&source=mic") as ws:
        for i in range(0, len(audio), 1600):
            await ws.send(audio[i:i + 1600].tobytes())
            await asyncio.sleep(0.1)
            try:
                while True:
                    m = json.loads(await asyncio.wait_for(ws.recv(), 0.001))
                    if m["type"] == "commit":
                        commit = m["stream_ms"]
                    if m["type"] == "speech_end":
                        raise StopAsyncIteration
            except asyncio.TimeoutError:
                pass
            except StopAsyncIteration:
                await asyncio.sleep(0.3)           # a few more chunks' worth of commits could arrive here
                try:
                    while True:
                        m = json.loads(await asyncio.wait_for(ws.recv(), 0.05))
                        if m["type"] == "commit":
                            commit = m["stream_ms"]
                except asyncio.TimeoutError:
                    pass
                break
    fake_asr.final_delay = 0.0
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&source=mic&offset_ms={commit}") as ws:
        await send_audio(ws, audio[commit * SR // 1000:])
        await collect(ws, lambda m: any(x["type"] == "final" and not x.get("replayed") for x in m), timeout=6)
    assert len(gateway_module.STORE.utterances(SID)) == 1


async def test_live_stream_clock_after_restart_and_long_hole():
    """I1: a fresh LiveStream that starts at 300 s (gateway restart) or jumps a > 120 s hole keeps stream time."""
    from server.mvp.live import LiveStream
    port = free_port()
    srv = start_fake_diar(port, lambda ms: 0)
    try:
        ls = LiveStream(SID, "mic")
        assert await ls.ensure_diar(f"ws://127.0.0.1:{port}/ws")
        await ls.send_audio(300 * SR, np.full(2 * SR, 1000, "<i2"))
        await ls.wait_covered(301_000, 3)
        assert ls.timeline.covered_ms >= 301_000 and ls.timeline.speaker_at(300_500) == 0
        await ls.send_audio(500 * SR, np.full(2 * SR, 1000, "<i2"))
        await ls.wait_covered(501_000, 3)
        assert ls.timeline.covered_ms >= 501_000 and ls.timeline.speaker_at(500_500) == 0
        assert ls.timeline.speaker_at(400_000) is None
        await ls.close()
    finally:
        srv.stop()


async def test_setup_failure_does_not_leak_upstream(gateway_url, gateway_module):
    """I3: a bad parameter after the worker connection must not leave the connection counted (busy banner)."""
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&floor_db=abc") as ws:
        try:
            await asyncio.wait_for(ws.recv(), 2)
        except Exception:
            pass
    await asyncio.sleep(0.3)
    assert gateway_module.UPSTREAM_OPEN["fake_asr"] == 0


def test_dedup_keeps_longer_new_final(tmp_path):
    """I4: a re-transcribed final that merges a stored one with new speech is kept (no speech lost)."""
    from server.mvp.store import SessionStore
    st = SessionStore(str(tmp_path)); st.open(SID, {})
    r = lambda u, a, b: {"utt_id": u, "source": "mic", "start_ms": a, "end_ms": b, "text": u}
    assert st.append_final(SID, r("mic-0", 0, 4000))
    assert st.append_final(SID, r("mic-500", 500, 12000)) is True
    assert st.append_final(SID, r("mic-1000", 1000, 3000)) is False


def test_gaps_in_session_api_and_export(gateway_module):
    """I2 (server side): stored gap events are returned with the session and shown in exports."""
    st = gateway_module.STORE
    st.open(SID, {})
    st.append_final(SID, {"utt_id": "mic-0", "source": "mic", "start_ms": 0, "end_ms": 1000, "text": "앞"})
    st.append_event(SID, {"type": "gap", "source": "mic", "from_ms": 2000, "to_ms": 182000})
    st.append_final(SID, {"utt_id": "mic-190000", "source": "mic", "start_ms": 190000, "end_ms": 191000, "text": "뒤"})
    with TestClient(gateway_module.app) as c:
        j = c.get(f"/api/sessions/{SID}").json()
        assert j["gaps"] == [{"source": "mic", "from_ms": 2000, "to_ms": 182000}]
        lines = c.get(f"/api/sessions/{SID}/export?fmt=txt").text.splitlines()
        assert [l.split(": ")[-1] if "누락" not in l else "GAP" for l in lines] == ["앞", "GAP", "뒤"]
