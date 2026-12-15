import time

import pytest
import websockets

from tests.fakes import SR, free_port, speech_like, start_fake_diar
from tests.test_ws_session import collect, finals, send_audio

SID = "0123abcd-0000-4000-8000-0000000000bb"


@pytest.fixture
def diar_factory(monkeypatch):
    from common import registry
    servers = []

    def make(schedule):
        port = free_port()
        srv = start_fake_diar(port, schedule)
        monkeypatch.setitem(registry.DIAR, "port", port)
        servers.append(srv)
        return srv
    yield make
    for s in servers:
        s.stop()


def kind(msgs, k):
    return [m for m in msgs if m["type"] == k]


def got(k, n=1):
    return lambda msgs: len(kind(msgs, k)) >= n


async def test_speaker_label_after_final(gateway_url, diar_factory, gateway_module):
    diar_factory(lambda ms: 0)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&diar=1") as ws:
        await send_audio(ws, speech_like(reps=1))
        msgs = await collect(ws, got("speaker"), timeout=6)
    (f,) = finals(msgs)
    (s,) = kind(msgs, "speaker")
    assert s["utt_id"] == f["utt_id"] and s["speaker"] == "S1" and 0 <= s["delay_ms"] < 3000
    assert gateway_module.STORE.utterances(SID)[0]["speaker"] == "S1"


async def test_revise_on_speaker_change(gateway_url, diar_factory, gateway_module):
    def sched(ms):
        if 1500 <= ms < 2700:
            return 0
        if 2700 <= ms < 4500:
            return 1
        return None
    diar_factory(sched)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&diar=1") as ws:
        await send_audio(ws, speech_like(reps=1))
        msgs = await collect(ws, lambda m: kind(m, "revise") or kind(m, "speaker"), timeout=6)
    (f,) = finals(msgs)
    (r,) = kind(msgs, "revise")
    assert r["utt_id"] == f["utt_id"]
    assert [p["speaker"] for p in r["parts"]] == ["S1", "S2"]
    assert abs(r["parts"][1]["start_ms"] - 2700) <= 80
    assert r["parts"][0]["start_ms"] == f["start_ms"] and r["parts"][-1]["end_ms"] == f["end_ms"]
    # the parts carry the final's own words (re-transcribed parts only show where to cut), so accuracy is kept
    assert " ".join(p["text"] for p in r["parts"]) == f["text"]
    us = gateway_module.STORE.utterances(SID)
    assert [u["speaker"] for u in us] == ["S1", "S2"]


async def test_text_flows_without_diar_worker(gateway_url, monkeypatch):
    from common import registry
    monkeypatch.setitem(registry.DIAR, "port", free_port())        # nobody listens there
    t = time.monotonic()
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&diar=1") as ws:
        await send_audio(ws, speech_like(reps=1))
        msgs = await collect(ws, got("speaker"), timeout=6)
    assert len(finals(msgs)) == 1
    (s,) = kind(msgs, "speaker")
    assert s["speaker"] is None and time.monotonic() - t < 6


async def test_diar_not_resent_on_reconnect(gateway_url, diar_factory):
    d = diar_factory(lambda ms: 0)
    audio = speech_like(reps=2)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&diar=1") as ws:
        await send_audio(ws, audio[:int(SR * 6.0)])
        await collect(ws, got("speaker"), timeout=6)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&diar=1&offset_ms=0") as ws:
        await send_audio(ws, audio)
        await collect(ws, got("speaker"), timeout=6)
    assert d.stats["received_samples"] == len(audio)
    assert d.stats["connections"] == 1


async def test_no_diar_without_flag(gateway_url, diar_factory):
    d = diar_factory(lambda ms: 0)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}") as ws:
        await send_audio(ws, speech_like(reps=1))
        msgs = await collect(ws, got("final"), timeout=4)
        msgs += await collect(ws, lambda m: False, timeout=0.5)
    assert not kind(msgs, "speaker") and d.stats["connections"] == 0


async def test_revise_many_parts_on_busy_worker(gateway_url, diar_factory, gateway_module, fake_asr):
    """Quick turn-taking inside one long utterance: 5+ parts re-transcribed one at a time (0.5 s each; the real shared
    worker takes ~0.35 s per 3 s part) must still end in a revise, not fall back to one majority label after a fixed
    2 s budget."""
    fake_asr.transcribe_delay = 0.5
    fake_asr.final_words = 20

    def sched(ms):
        return (ms // 700) % 2 if 1000 <= ms < 7400 else None
    diar_factory(sched)
    audio = speech_like(seconds_speech=4.0, reps=1)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&diar=1") as ws:
        await send_audio(ws, audio)
        msgs = await collect(ws, lambda m: kind(m, "revise") or kind(m, "speaker"), timeout=15)
    (r,) = kind(msgs, "revise")
    assert len(r["parts"]) >= 5
    (f,) = finals(msgs)
    assert " ".join(p["text"] for p in r["parts"]) == f["text"]
    assert [p["speaker"] for p in r["parts"]][:2] in (["S1", "S2"], ["S2", "S1"])


def _turns(ms):
    if 1500 <= ms < 2700:
        return 0
    if 2700 <= ms < 4500:
        return 1
    return None


async def test_split_at_word_timestamps_without_retranscribing(gateway_url, diar_factory, gateway_module, fake_asr):
    """A final with timed words is cut at the words where the speaker changes: no part goes back to the ASR."""
    fake_asr.word_times = True
    fake_asr.final_words = 20
    diar_factory(_turns)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&diar=1") as ws:
        await send_audio(ws, speech_like(reps=1))
        msgs = await collect(ws, lambda m: kind(m, "revise") or kind(m, "speaker"), timeout=6)
    (f,) = finals(msgs)
    (r,) = kind(msgs, "revise")
    assert r["split"] == "words" and r["asr_calls"] == 0 and fake_asr.transcribe_calls == 0
    assert [p["speaker"] for p in r["parts"]] == ["S1", "S2"]
    assert abs(r["parts"][1]["start_ms"] - 2700) <= 300           # between the last word of S1 and the first of S2
    assert r["parts"][0]["start_ms"] == f["start_ms"] and r["parts"][-1]["end_ms"] == f["end_ms"]
    assert " ".join(p["text"] for p in r["parts"]) == f["text"]
    assert [u["speaker"] for u in gateway_module.STORE.utterances(SID)] == ["S1", "S2"]


async def test_retx_mode_ignores_word_timestamps(gateway_url, diar_factory, gateway_module, fake_asr, monkeypatch):
    """STT_SPEAKER_SPLIT=retx keeps the re-transcription split (A/B comparison), even when the final has words."""
    monkeypatch.setattr(gateway_module, "SPEAKER_SPLIT", "retx")
    fake_asr.word_times = True
    diar_factory(_turns)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&diar=1") as ws:
        await send_audio(ws, speech_like(reps=1))
        msgs = await collect(ws, lambda m: kind(m, "revise") or kind(m, "speaker"), timeout=6)
    (r,) = kind(msgs, "revise")
    assert r["split"] == "retx" and r["asr_calls"] == 2 == fake_asr.transcribe_calls


async def test_final_without_words_falls_back_to_retranscribing(gateway_url, diar_factory, fake_asr):
    """Models that do not time words (qwen_ko) keep the re-transcription split."""
    diar_factory(_turns)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&diar=1") as ws:
        await send_audio(ws, speech_like(reps=1))
        msgs = await collect(ws, lambda m: kind(m, "revise") or kind(m, "speaker"), timeout=6)
    (r,) = kind(msgs, "revise")
    assert r["split"] == "retx" and r["asr_calls"] == 2


async def test_single_speaker_label_from_words(gateway_url, diar_factory, fake_asr):
    fake_asr.word_times = True
    diar_factory(lambda ms: 0)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&diar=1") as ws:
        await send_audio(ws, speech_like(reps=1))
        msgs = await collect(ws, got("speaker"), timeout=6)
    (s,) = kind(msgs, "speaker")
    assert s["speaker"] == "S1" and s["split"] == "words" and s["asr_calls"] == 0


async def test_words_dropped_when_the_text_changed(gateway_url, diar_factory, gateway_module, fake_asr, monkeypatch):
    """The guard rewrote the final: its words no longer fit the text, so they are not stored and the split falls back
    to re-transcribing."""
    monkeypatch.setattr(gateway_module, "guard_text", lambda t, final=False: (t + " 끝", ["test"]))
    fake_asr.word_times = True
    diar_factory(_turns)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&diar=1") as ws:
        await send_audio(ws, speech_like(reps=1))
        msgs = await collect(ws, lambda m: kind(m, "revise") or kind(m, "speaker"), timeout=6)
    (f,) = finals(msgs)
    assert "words" not in f
    (r,) = kind(msgs, "revise")
    assert r["split"] == "retx"
    stored = [o for o in gateway_module.STORE._lines(SID) if o.get("type") == "final"]
    assert stored and all("words" not in o for o in stored)
