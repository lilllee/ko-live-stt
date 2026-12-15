import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from diar_score import der, utterance_labels  # noqa: E402


def seg(a, b, s):
    return {"start_ms": a, "end_ms": b, "speaker": s}


def test_perfect_match_under_any_label_names():
    ref = [seg(0, 1000, "T0"), seg(1000, 2000, "T1")]
    hyp = [seg(0, 1000, "B"), seg(1000, 2000, "A")]
    r = der(ref, hyp)
    assert r["der"] == 0.0
    assert r["n_ref_spk"] == 2 and r["n_hyp_spk"] == 2


def test_two_people_merged_into_one_is_half_confusion():
    ref = [seg(0, 1000, "T0"), seg(1000, 2000, "T1")]
    hyp = [seg(0, 2000, "A")]
    r = der(ref, hyp)
    assert r["der"] == 50.0
    assert r["conf"] == 50.0 and r["miss"] == 0.0 and r["fa"] == 0.0
    assert r["n_hyp_spk"] == 1


def test_missed_and_false_speech():
    ref = [seg(0, 1000, "T0")]
    hyp = [seg(500, 1500, "A")]
    r = der(ref, hyp)
    assert r["miss"] == 50.0 and r["fa"] == 50.0 and r["conf"] == 0.0
    assert r["der"] == 100.0


def test_overlap_in_reference_is_counted_per_speaker():
    ref = [seg(0, 1000, "T0"), seg(0, 1000, "T1")]
    hyp = [seg(0, 1000, "A")]
    r = der(ref, hyp)
    assert r["miss"] == 50.0 and r["der"] == 50.0


def test_utterance_gets_majority_speaker_of_its_span():
    hyp = [seg(0, 1200, "A"), seg(1200, 3000, "B")]
    utts = [{"start_ms": 0, "end_ms": 1000, "text": "x"}, {"start_ms": 1000, "end_ms": 3000, "text": "y"},
            {"start_ms": 5000, "end_ms": 6000, "text": "z"}]
    assert utterance_labels(utts, hyp) == ["A", "B", "-"]


def test_turn_check_counts_dialogue_cues_split_into_two_speakers():
    from diar_score import turn_check
    cues = [{"start_ms": 0, "end_ms": 2000, "dialogue": True},      # A then B: split
            {"start_ms": 3000, "end_ms": 5000, "dialogue": True},   # only A: not split
            {"start_ms": 6000, "end_ms": 8000, "dialogue": False},  # one speaker, labelled one: fine
            {"start_ms": 9000, "end_ms": 11000, "dialogue": False}]  # one speaker, labelled two: wrongly split
    hyp = [seg(0, 1000, "A"), seg(1000, 2000, "B"), seg(3000, 4950, "A"), seg(4950, 5000, "B"),
           seg(6000, 8000, "A"), seg(9000, 10000, "A"), seg(10000, 11000, "B")]
    r = turn_check(cues, hyp, min_ms=160)
    assert r == {"dialogue_cues": 2, "dialogue_split": 50.0, "single_cues": 2, "single_split": 50.0}


def test_cues_from_subtitles_marks_dash_dialogue(tmp_path):
    from diar_score import cues_from_subs
    vtt = tmp_path / "a.vtt"
    vtt.write_text("WEBVTT\n\n00:10:01.000 --> 00:10:02.500\n- 안녕하세요?\n- 네, 안녕하세요?\n\n"
                   "00:10:03.000 --> 00:10:04.000\n혼자 하는 말\n\n00:20:01.000 --> 00:20:02.000\n범위 밖\n", encoding="utf-8")
    cues = cues_from_subs(str(vtt), 600, 1200)
    assert cues == [{"start_ms": 1000, "end_ms": 2500, "dialogue": True},
                    {"start_ms": 3000, "end_ms": 4000, "dialogue": False}]


def test_segments_from_utterances_keeps_labelled_ones():
    from diar_score import segments_from_utterances
    utts = [{"start_ms": 0, "end_ms": 900, "text": "a", "speaker": "S1"},
            {"start_ms": 1000, "end_ms": 1500, "text": "b"},
            {"start_ms": 1600, "end_ms": 2500, "text": "c", "speaker": "S2"}]
    assert segments_from_utterances(utts) == [seg(0, 900, "S1"), seg(1600, 2500, "S2")]
