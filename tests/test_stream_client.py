import importlib.util
import os

import numpy as np

from tests.fakes import speech_like

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


sc = load("stream_client")
de = load("diar_eval")


def test_python_resend_buffer_matches_js_rules():
    b = sc.ResendBuffer(max_ms=1000)
    b.push(np.zeros(1600 * 15, "<i2"))                 # 1.5 s
    assert (b.start_ms, b.end_ms) == (500, 1500) and b.take_gaps() == [{"from_ms": 0, "to_ms": 500}]
    b.commit(1000)
    assert b.start_ms == 1000 and len(b.slice(1000)) == 8000
    k = sc.Backoff()
    assert [k.next(), k.next(), k.next()] == [500, 650, 845]


async def test_drop_and_resume_no_duplicates(gateway_url, gateway_module):
    audio = np.concatenate([speech_like(reps=3), np.zeros(16000 * 2, "<i2")])
    plain = await sc.run(audio, url=gateway_url, model="fake_asr", source="phone",
                         session="0123abcd-0000-4000-8000-0000000000d1", speed=4)
    dropped = await sc.run(audio, url=gateway_url, model="fake_asr", source="phone",
                           session="0123abcd-0000-4000-8000-0000000000d2", speed=4, drop_at=2.5)
    assert dropped["reconnects"] == 1
    assert plain["n_finals"] == dropped["n_finals"] == 3
    utts = gateway_module.STORE.utterances("0123abcd-0000-4000-8000-0000000000d2")
    assert len(utts) == 3
    spans = sorted((u["start_ms"], u["end_ms"]) for u in utts)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))     # no overlapping (= duplicated) utterances


def test_label_accuracy_mapping():
    ref = [{"start_ms": 0, "end_ms": 1000, "speaker": "A"}, {"start_ms": 1000, "end_ms": 2000, "speaker": "B"},
           {"start_ms": 2000, "end_ms": 3000, "speaker": "A"}]
    utts = [{"start_ms": 0, "end_ms": 1000, "speaker": "S2"}, {"start_ms": 1000, "end_ms": 2000, "speaker": "S1"},
            {"start_ms": 2000, "end_ms": 3000, "speaker": "S2"}]
    r = de.evaluate(utts, ref)
    assert r["label_accuracy"] == 1.0 and r["mixed_utterances"] == 0


def test_mixed_utterance_counted():
    ref = [{"start_ms": 0, "end_ms": 1000, "speaker": "A"}, {"start_ms": 1000, "end_ms": 2000, "speaker": "B"}]
    utts = [{"start_ms": 0, "end_ms": 2000, "speaker": "S1"}]
    assert de.evaluate(utts, ref)["mixed_utterances"] == 1


async def test_waits_for_slow_last_final(gateway_url, fake_asr):
    fake_asr.final_delay = 4.5                           # longer than 3 s of silence from the server
    audio = speech_like(reps=1)[:16000 * 3]              # ends inside the utterance: its final comes after `end`
    r = await sc.run(audio, url=gateway_url, model="fake_asr", source="phone",
                     session="0123abcd-0000-4000-8000-0000000000d3", speed=8)
    assert r["n_finals"] == 1


async def test_label_latency_and_asr_calls(gateway_url, gateway_module, fake_asr, monkeypatch):
    """speech end -> label is the sum of each utterance's speech end -> final and final -> label; the extra ASR calls
    of the speaker split are counted."""
    from common import registry
    from tests.fakes import free_port, start_fake_diar
    port = free_port()
    d = start_fake_diar(port, lambda ms: 0 if ms < 3000 else 1)
    monkeypatch.setitem(registry.DIAR, "port", port)
    fake_asr.word_times = True
    fake_asr.final_words = 10
    try:
        r = await sc.run(speech_like(reps=1), url=gateway_url, model="fake_asr", source="phone", diar=True,
                         session="0123abcd-0000-4000-8000-0000000000d4", speed=1.0)   # faster counts as catch-up
    finally:
        d.stop()
    assert r["n_original_finals"] == 1 and r["n_revise"] == 1
    assert r["extra_asr_calls"] == 0 and r["label_split"] == {"words": 1}
    (pair,) = r["label_pairs"]
    assert pair["speech_end_to_label_ms"] == pair["speech_end_to_final_ms"] + pair["final_to_label_ms"]
    assert r["speech_end_to_label_ms"]["p50"] == pair["speech_end_to_label_ms"]
    assert r["speech_end_to_final_list"] == [pair["speech_end_to_final_ms"]]     # raw values, pooled by load tests
    assert r["label_delay_list"] == [pair["final_to_label_ms"]]


def test_partial_stats_gaps_first_display_lag_and_late():
    """Per utterance: gaps between partial updates, first display after the utterance's audio started, and how old
    the newest audio a partial covers is when it arrives; a partial after its utterance's final counts as late."""
    t0 = 100.0                                            # real-time sending started here (stream position 0)
    parts = [  # (arrival, utt, seq, stream_ms, audio_ms, late)
        (t0 + 2.3, 0, 1, 2200, 1000, False), (t0 + 3.4, 0, 2, 3200, 2000, False), (t0 + 5.9, 0, 3, 5700, 4500, False),
        (t0 + 9.5, 1, 1, 9100, 1000, False), (t0 + 9.8, 0, 4, 6000, 4800, True)]
    s = sc.partial_stats(parts, t0, speed=1.0)
    assert s["partial_gap_list"] == [1100.0, 2500.0]
    assert s["partial_first_list"] == [1100.0, 1400.0]   # 2.3 s - (2200-1000) ms ; 9.5 s - (9100-1000) ms
    assert s["partial_lag_list"] == [100.0, 200.0, 200.0, 400.0]
    assert s["n_partials"] == 5 and s["late_partials"] == 1


def test_final_integrity_counts_missing_duplicate_and_out_of_order_finals():
    assert sc.final_integrity([0, 1, 2, 3]) == {"n": 4, "missing": 0, "duplicates": 0, "inversions": 0}
    assert sc.final_integrity([0, 2, 1, 1, 4]) == {"n": 5, "missing": 1, "duplicates": 1, "inversions": 1}
    assert sc.final_integrity([]) == {"n": 0, "missing": 0, "duplicates": 0, "inversions": 0}
