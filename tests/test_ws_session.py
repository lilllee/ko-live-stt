import asyncio
import json
import os
import time

import numpy as np
import websockets

from tests.fakes import SR, speech_like

SID = "0123abcd-0000-4000-8000-0000000000aa"
OLD_FINAL_KEYS = {"type", "utt", "text", "audio_ms", "finalize_ms", "compute_ms", "rtf", "stream_ms", "end_to_final_ms",
                  "voiced_ms", "voiced_db"}


async def send_audio(ws, audio, paced=False, chunk=1600):
    for i in range(0, len(audio), chunk):
        await ws.send(audio[i:i + chunk].tobytes())
        if paced:
            await asyncio.sleep(chunk / SR)


async def collect(ws, done, timeout=8.0):
    """Receive JSON messages until done(msgs) is true or timeout."""
    msgs, t_end = [], time.monotonic() + timeout
    while not done(msgs) and time.monotonic() < t_end:
        try:
            m = await asyncio.wait_for(ws.recv(), timeout=max(0.05, t_end - time.monotonic()))
        except asyncio.TimeoutError:
            break
        msgs.append(json.loads(m))
    return msgs


def finals(msgs):
    return [m for m in msgs if m["type"] == "final"]


def n_finals(n):
    return lambda msgs: len([m for m in msgs if m["type"] == "final" and not m.get("replayed")]) >= n


async def test_no_session_unchanged(gateway_url):
    async with websockets.connect(gateway_url + "?model=fake_asr&vad=1") as ws:
        await send_audio(ws, speech_like(reps=2))
        msgs = await collect(ws, n_finals(2))
    fs = finals(msgs)
    assert len(fs) == 2
    for f in fs:      # end_to_final_ms is (already before this change) missing when finals of two utterances overlap
        assert OLD_FINAL_KEYS - {"end_to_final_ms"} <= set(f) <= OLD_FINAL_KEYS
    assert not [m for m in msgs if m["type"] == "commit"]


async def test_session_final_fields_and_store(gateway_url, gateway_module):
    t0 = 1_700_000_000_000
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&source=mic&t0_unix_ms={t0}") as ws:
        await send_audio(ws, speech_like(reps=1), paced=True)
        msgs = await collect(ws, n_finals(1))
    (f,) = finals(msgs)
    assert f["utt_id"] == f"mic-{f['start_ms']}" and f["source"] == "mic" and f["end_ms"] > f["start_ms"]
    assert f["start_unix_ms"] == t0 + f["start_ms"] and f["end_unix_ms"] == t0 + f["end_ms"]
    assert f["catchup"] is False
    assert f["speech_end_to_final_ms"] >= 600, f
    us = gateway_module.STORE.utterances(SID)
    assert [u["utt_id"] for u in us] == [f["utt_id"]] and us[0]["speech_end_to_final_ms"] == f["speech_end_to_final_ms"]


async def test_commit_messages_monotonic(gateway_url):
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}") as ws:
        await send_audio(ws, speech_like(reps=2))
        msgs = await collect(ws, n_finals(2))
        msgs += await collect(ws, lambda m: False, timeout=0.5)
    cs = [m["stream_ms"] for m in msgs if m["type"] == "commit"]
    assert len(cs) >= 2 and cs == sorted(cs)
    assert cs[-1] >= finals(msgs)[0]["end_ms"] - 500


async def test_resume_replays_and_dedups(gateway_url, gateway_module):
    audio = speech_like(reps=2)
    first = audio[:int(SR * 6.0)]            # 1.5 s silence + 3 s speech + 1.5 s silence: exactly one utterance
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}") as ws:
        await send_audio(ws, first)
        m1 = finals(await collect(ws, n_finals(1)))
    assert len(m1) == 1
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&offset_ms=0") as ws:
        await send_audio(ws, audio)
        msgs = await collect(ws, n_finals(1), timeout=8)
        msgs += await collect(ws, lambda m: False, timeout=0.7)
    rep = [m for m in finals(msgs) if m.get("replayed")]
    new = [m for m in finals(msgs) if not m.get("replayed")]
    assert [m["utt_id"] for m in rep] == [m1[0]["utt_id"]]
    assert len(new) == 1 and new[0]["start_ms"] > m1[0]["end_ms"]
    assert len(gateway_module.STORE.utterances(SID)) == 2
    assert gateway_module.STORE.events(SID, "reconnect") == []      # offset 0 is not a resume point


async def test_two_sources_one_session(gateway_url, gateway_module):
    async def one(source):
        async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&source={source}") as ws:
            await send_audio(ws, speech_like(reps=1))
            return finals(await collect(ws, n_finals(1)))
    a, b = await asyncio.gather(one("mic"), one("sys"))
    assert len(a) == 1 and len(b) == 1
    assert sorted(u["source"] for u in gateway_module.STORE.utterances(SID)) == ["mic", "sys"]


async def test_gap_and_reconnect_events_are_stored(gateway_url, gateway_module):
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&offset_ms=4000") as ws:
        await ws.send(json.dumps({"type": "gap", "from_ms": 0, "to_ms": 5000}))
        await ws.send(json.dumps({"type": "live"}))
        await collect(ws, lambda m: False, timeout=0.5)
    (g,) = gateway_module.STORE.events(SID, "gap")
    assert (g["source"], g["from_ms"], g["to_ms"]) == ("mic", 0, 5000)
    (r,) = gateway_module.STORE.events(SID, "reconnect")
    assert r["offset_ms"] == 4000


async def test_offset_shifts_positions(gateway_url):
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&offset_ms=10000") as ws:
        await send_audio(ws, speech_like(reps=1))
        (f,) = finals(await collect(ws, n_finals(1)))
    assert f["start_ms"] >= 10000


async def test_catchup_finals_have_no_latency(gateway_url):
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}") as ws:
        await send_audio(ws, speech_like(reps=1))          # much faster than real time = re-sent buffer
        (f,) = finals(await collect(ws, n_finals(1)))
    assert f["catchup"] is True and f["speech_end_to_final_ms"] is None


async def test_session_audio_saved(gateway_url, gateway_module):
    audio = speech_like(reps=1)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&save=1&offset_ms=1000") as ws:
        await send_audio(ws, audio)
        await collect(ws, n_finals(1))
    st = gateway_module.STORE
    raw = np.fromfile(os.path.join(st.root, st.dirs[SID], "mic.raw"), "<i2")
    assert len(raw) == SR + len(audio) and (raw[SR:] == audio).all()


async def test_bad_session_id_rejected(gateway_url):
    async with websockets.connect(gateway_url + "?model=fake_asr&session=../x") as ws:
        m = json.loads(await ws.recv())
    assert m["type"] == "error"


async def test_stale_and_late_partials_never_reach_the_page(gateway_url, fake_asr):
    """Partials carry the worker's utterance number and a sequence number: one that arrives after its utterance's
    final, or after a newer partial of the same utterance, is dropped so it cannot replace the final on screen."""
    fake_asr.partial_seqs = [1, 3, 2]                    # 2 arrives after 3
    fake_asr.late_partial = True                         # one more after the final
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&source=mic") as ws:
        await send_audio(ws, speech_like(reps=2), paced=True)
        msgs = await collect(ws, n_finals(2))
        msgs += await collect(ws, lambda m: False, timeout=0.5)
    shown = [(m["utt"], m["seq"]) for m in msgs if m["type"] == "partial"]
    assert shown == [(0, 1), (0, 3), (1, 1), (1, 3)]
    assert not [m for m in msgs if m["type"] == "partial" and m["text"].startswith("late")]
