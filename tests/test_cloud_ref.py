"""Cloud reference benchmark (scripts/cloud_ref.py): the offline parts. Nothing here opens a network connection."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import cloud_ref as cr  # noqa: E402


def test_env_file_gives_keys_without_exporting_them(tmp_path, monkeypatch):
    p = tmp_path / ".env"
    p.write_text("# comment\nDEEPGRAM=dgkey123\nexport ASSEMBLY='askey456'\n\nOTHER=x\n")
    monkeypatch.delenv("DEEPGRAM", raising=False)
    keys = cr.load_env(str(p))
    assert keys["DEEPGRAM"] == "dgkey123" and keys["ASSEMBLY"] == "askey456"
    assert "DEEPGRAM" not in os.environ
    assert cr.redact(keys["DEEPGRAM"]) == "dg…(8)"


def test_only_the_public_evaluation_clips_may_be_sent(tmp_path):
    ok = os.path.join(cr.ROOT, "results", "diar_compare", "wav", "lz_0-600.wav")
    assert cr.allowed_audio(ok)
    for bad in (os.path.join(cr.ROOT, "results", "sessions", "x", "audio.raw"), str(tmp_path / "meeting.wav"),
                os.path.join(cr.ROOT, "eval_media", "ui_two_speakers.wav")):
        with pytest.raises(cr.Refused):
            cr.allowed_audio(bad)


def test_ledger_caps_audio_minutes_per_provider(tmp_path):
    led = cr.Ledger(str(tmp_path / "ledger.jsonl"), max_minutes=1.0)
    led.reserve("deepgram", 30.0)
    led.record("deepgram", audio_s=30.0, session_s=31.0, run="r1")
    led.reserve("deepgram", 30.0)                          # exactly at the cap is fine
    with pytest.raises(cr.Refused):
        led.reserve("deepgram", 30.1)
    led.reserve("assembly", 59.0)                          # other provider has its own budget
    rows = [json.loads(l) for l in open(tmp_path / "ledger.jsonl")]
    assert rows == [{"provider": "deepgram", "audio_s": 30.0, "session_s": 31.0, "run": "r1", "at": rows[0]["at"]}]


def test_deepgram_results_become_partial_and_final_events():
    msg = {"type": "Results", "start": 1.0, "duration": 2.5, "is_final": True, "speech_final": True,
           "channel": {"alternatives": [{"transcript": "안녕하세요", "confidence": 0.9,
                                          "words": [{"word": "안녕하세요", "start": 1.2, "end": 2.0, "speaker": 0}]}]}}
    ev = cr.deepgram_event(msg, t_recv=10.0)
    assert ev == {"kind": "final", "t": 10.0, "text": "안녕하세요", "start_ms": 1000, "end_ms": 3500,
                  "words": [{"text": "안녕하세요", "start_ms": 1200, "end_ms": 2000, "speaker": 0}], "speech_final": True}
    msg["is_final"] = False
    assert cr.deepgram_event(msg, 10.0)["kind"] == "partial"
    assert cr.deepgram_event({"type": "Metadata"}, 10.0) is None
    msg["channel"]["alternatives"][0]["transcript"] = ""
    assert cr.deepgram_event(msg, 10.0) is None            # empty interim: nothing to show


def test_assembly_turns_become_events_and_only_formatted_end_of_turn_is_final():
    words = [{"text": "안녕", "start": 500, "end": 900, "confidence": 0.8, "word_is_final": True, "speaker": "A"}]
    base = {"type": "Turn", "turn_order": 0, "transcript": "안녕", "words": words}
    assert cr.assembly_event({**base, "end_of_turn": False, "turn_is_formatted": False}, 5.0)["kind"] == "partial"
    assert cr.assembly_event({**base, "end_of_turn": True, "turn_is_formatted": False}, 5.0)["kind"] == "partial"
    ev = cr.assembly_event({**base, "end_of_turn": True, "turn_is_formatted": True, "transcript": "안녕."}, 5.0)
    assert ev["kind"] == "final" and ev["text"] == "안녕." and ev["start_ms"] == 500 and ev["end_ms"] == 900
    assert ev["words"] == [{"text": "안녕", "start_ms": 500, "end_ms": 900, "speaker": "A"}]
    assert cr.assembly_event({"type": "Begin", "id": "x"}, 5.0) is None


def test_latency_is_final_arrival_minus_when_its_last_audio_was_sent():
    # chunk of 100 ms at audio position p was handed to the socket at wall time 100 + p/1000
    sent = [(p, 100.0 + p / 1000) for p in range(0, 3000, 100)]
    ev = [{"kind": "partial", "t": 101.3, "end_ms": 1000}, {"kind": "final", "t": 102.9, "end_ms": 2000, "text": "a"},
          {"kind": "partial", "t": 105.0, "end_ms": 2800}, {"kind": "final", "t": 103.9, "end_ms": 2950, "text": "b"}]
    lat = cr.latencies(ev, sent)
    assert lat["final_e2f_ms"] == [1000, 1000]              # 102.9 - 101.9 (frame 1900-2000) ; 103.9 - 102.9 (frame 2900-3000)
    assert lat["gaps_ms"] == [1600, 1000, 1100]              # between consecutive messages in arrival order
    assert lat["stalls_3s"] == 0


def test_summary_scores_finals_against_the_subtitles_of_the_clip(tmp_path):
    vtt = tmp_path / "x.vtt"
    vtt.write_text("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n안녕하세요\n\n00:10:01.000 --> 00:10:02.000\n나중\n")
    run = {"provider": "deepgram", "clip": "lz", "vtt": str(vtt), "from_s": 0, "to_s": 600,
           "events": [{"kind": "final", "t": 1.0, "text": "안녕 하세요", "start_ms": 900, "end_ms": 2100, "words": []}],
           "sent": [(p, p / 1000) for p in range(0, 3000, 100)], "audio_s": 3.0, "session_s": 3.5}
    s = cr.score_run(run)
    assert s["cer"] == 0.0 and s["ref_chars"] == 5 and s["finals"] == 1
