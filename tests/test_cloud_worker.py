"""Cloud test worker (server/cloud_worker.py): message mapping and the registry gate. No network."""
import importlib
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from server import cloud_worker as cw  # noqa: E402


def test_cloud_models_exist_only_when_the_test_switch_is_on(monkeypatch):
    import common.registry as reg
    monkeypatch.delenv("STT_CLOUD_TEST", raising=False)
    importlib.reload(reg)
    assert not any(m.get("cloud") for m in reg.MODELS.values())
    monkeypatch.setenv("STT_CLOUD_TEST", "1")
    importlib.reload(reg)
    assert reg.MODELS["cloud_dg"]["cloud"] and reg.MODELS["cloud_aai"]["cloud"]
    assert "[외부 전송]" in reg.MODELS["cloud_dg"]["title"]
    assert reg.MODELS["cloud_dg"]["port"] != reg.MODELS["cloud_aai"]["port"]
    with pytest.raises(KeyError):
        reg.make_engine("cloud_dg")
    monkeypatch.delenv("STT_CLOUD_TEST")
    importlib.reload(reg)


def dg(text_words, start, is_final, from_finalize=False):
    words = [{"word": w.rstrip(".,?"), "punctuated_word": w, "start": start + 0.5 * i, "end": start + 0.5 * i + 0.4}
             for i, w in enumerate(text_words)]
    return {"type": "Results", "start": start, "duration": 0.5 * len(text_words), "is_final": is_final,
            "from_finalize": from_finalize, "channel": {"alternatives": [{"transcript": " ".join(text_words), "words": words}]}}


def test_deepgram_utterance_accumulates_segments_and_times_words_from_the_utterance_start():
    u = cw.Utterance(cw.deepgram_event, stream_start_ms=10000)       # the utterance began 10 s into the cloud stream
    assert u.on(dg(["안녕"], 10.0, False)) == ("partial", "안녕")
    assert u.on(dg(["안녕하세요."], 10.0, True)) == ("partial", "안녕하세요.")
    assert u.on(dg(["반갑"], 11.0, False)) == ("partial", "안녕하세요. 반갑")
    assert u.on(dg(["반갑습니다."], 11.0, True, from_finalize=True)) == ("final", "안녕하세요. 반갑습니다.")
    text, words = u.result()
    assert text == "안녕하세요. 반갑습니다."
    assert words == [["안녕하세요.", 0, 400], ["반갑습니다.", 1000, 1400]]


def aai(transcript, words, end_of_turn, formatted):
    return {"type": "Turn", "turn_order": 1, "end_of_turn": end_of_turn, "turn_is_formatted": formatted,
            "transcript": transcript, "words": [{"text": t, "start": s, "end": e, "word_is_final": True} for t, s, e in words]}


def test_assembly_formatted_turn_is_the_final_and_its_tokens_carry_the_word_times():
    u = cw.Utterance(cw.assembly_event, stream_start_ms=2000)
    assert u.on(aai("네 안녕", [("네", 2000, 2300), ("안녕", 2400, 2900)], False, False)) == ("partial", "네 안녕")
    assert u.on(aai("네 안녕하세요", [("네", 2000, 2300), ("안녕하세요", 2400, 3100)], True, False)) == ("partial", "네 안녕하세요")
    assert u.on(aai("네, 안녕하세요.", [("네", 2000, 2300), ("안녕하세요", 2400, 3100)], True, True)) == ("final", "네, 안녕하세요.")
    assert u.result() == ("네, 안녕하세요.", [["네,", 0, 300], ["안녕하세요.", 400, 1100]])


def test_words_are_dropped_when_the_formatted_text_has_a_different_token_count():
    u = cw.Utterance(cw.assembly_event, stream_start_ms=0)
    u.on(aai("안녕 하세요.", [("안녕하세요", 0, 700)], True, True))
    assert u.result() == ("안녕 하세요.", None)


def test_empty_flush_gives_an_empty_final():
    u = cw.Utterance(cw.assembly_event, stream_start_ms=0)
    assert u.on({"type": "Turn", "end_of_turn": True, "turn_is_formatted": True, "transcript": "", "words": []}) == ("final", "")
    assert u.result() == ("", None)


def test_info_says_audio_leaves_the_machine():
    i = cw.info_for("cloud_dg", loaded=True)
    assert i["cloud"] is True and "외부" in i["streaming_kind"] and i["supports_terms"] is False
    assert i["params"]["provider"] == "deepgram" and "key" not in json_dump_lower(i)


def json_dump_lower(o):
    import json
    return json.dumps(o, ensure_ascii=False).lower()
