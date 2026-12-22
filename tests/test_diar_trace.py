"""scripts/diar_trace.py: frame accounting on synthetic labels with known answers (10 ms frames)."""
import numpy as np
import pytest

from scripts.diar_trace import (activity, probs_to_segments, time_accounting, extra_labels, overlap_metrics,
                                read_words, single_rates, span_reach, common_single)
from scripts.spk_embed_eval import centroid_agreement, der_collar, relabel_uncertain
from server.mvp.speakers import SpeakerTimeline


def seg(s, e, spk):
    return {"start_ms": s, "end_ms": e, "speaker": spk}


def test_time_accounting_separates_elapsed_time_from_speaker_time():
    ref = [seg(0, 2000, "A"), seg(1000, 3000, "B")]        # 3 s elapsed, 4 s of speakers, 1 s of overlap
    hyp = [seg(0, 1500, "x"), seg(2000, 3000, "y")]
    r = time_accounting(ref, hyp)
    assert r["ref_elapsed_frames"] == 300 and r["ref_speaker_frames"] == 400
    assert r["ref_overlap_elapsed_frames"] == 100
    # overlap 1.0-2.0 s: one of two found for 0.5 s (miss 50), nobody for 0.5 s (miss 100 speaker frames)
    assert r["miss_single"] == 0 and r["miss_overlap"] == 150 and r["miss_overlap_elapsed"] == 100
    assert r["miss"] == 150 and r["miss_pct"] == pytest.approx(37.5) == der_collar(ref, hyp)["miss"]


def test_missed_time_without_a_word_of_the_missed_speaker_is_a_pause_in_the_annotation():
    ref = [seg(0, 2000, "A")]
    r = time_accounting(ref, [seg(0, 500, "x")], words={"A": [(0, 500), (1500, 2000)]})
    assert r["miss"] == 150 and r["miss_on_word"] == 50 and r["miss_off_word"] == 100


def test_single_rates_have_different_denominators():
    ref = [seg(0, 1000, "A")]
    r = single_rates(ref, [seg(0, 400, "x"), seg(400, 500, "y")])
    assert r["ref_single"] == 100 and r["both_single"] == 50 and r["correct"] == 40
    assert r["acc_detected"] == pytest.approx(80.0) and r["acc_all_ref_single"] == pytest.approx(40.0)


def test_extra_label_is_found_by_mapping_not_by_its_number():
    ref = [seg(0, 3000, "A"), seg(3000, 6000, "B")]
    hyp = [seg(0, 400, "S0"), seg(400, 3000, "S1"), seg(3000, 6000, "S2")]
    r = extra_labels(ref, hyp)
    assert list(r) == ["S0"] and r["S0"]["first_ms"] == 0 and r["S0"]["last_ms"] == 400
    assert r["S0"]["ref_overlap_s"] == {"A": 0.4, "B": 0.0} and r["S0"]["segments"] == 1
    assert r["S0"]["ref_silence_s"] == 0.0


def test_overlap_metrics():
    ref = [seg(0, 2000, "A"), seg(1000, 2000, "B")]
    hyp = [seg(0, 2000, "x"), seg(500, 1500, "y")]
    m = overlap_metrics(ref, hyp)
    assert m["precision"] == pytest.approx(50.0) and m["recall"] == pytest.approx(50.0)
    assert m["two_right_s"] == 0.5 and m["false_overlap_single_s"] == 0.5


def test_timeline_keeps_both_probabilities_but_only_one_label():
    tl = SpeakerTimeline()
    tl.add(0, [[0.9, 0.8], [0.2, 0.7]])
    assert [tl.speaker_at(0), tl.speaker_at(80)] == [0, 1] and tl.probs_at(0) == [0.9, 0.8]
    assert probs_to_segments(np.array([[0.9, 0.8], [0.2, 0.7]]), 80) == [seg(0, 80, "S0"), seg(0, 160, "S1")]


def test_span_reach_needs_the_mean_over_the_span():
    tl = SpeakerTimeline()
    tl.add(0, [[0.9, 0.0]] * 5 + [[0.0, 0.7]] * 6 + [[0.9, 0.0]] * 5)
    assert span_reach(tl, 1, min_ms=400)["longest_ms"] >= 480
    assert span_reach(tl, 2, min_ms=400) is None


def test_read_words_skips_punctuation(tmp_path):
    p = tmp_path / "X.A.words.xml"
    p.write_text('<w nite:id="a" starttime="1.0" endtime="1.5">hi</w><w nite:id="b" starttime="1.5" endtime="1.5" '
                 'punc="true">.</w><vocalsound nite:id="c" starttime="2.0" endtime="2.5" type="laugh"/>')
    assert read_words([str(p)]) == ({"A": [(1000, 1500)]}, {"A": [(2000, 2500)]})


def test_common_single_compares_two_outputs_on_the_same_frames():
    ref = [seg(0, 1000, "A"), seg(1000, 2000, "B")]
    r = common_single(ref, [seg(0, 1000, "x"), seg(1000, 2000, "y")], [seg(0, 500, "p"), seg(1000, 2000, "q")])
    assert r["frames"] == 150 and r["share_of_ref_single"] == pytest.approx(75.0)
    assert r["acc_a"] == r["acc_b"] == 100.0


# ---- what relabeling (D2) can and cannot repair --------------------------------------------------------------
A, B = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def test_two_people_merged_into_one_label_cannot_be_separated_by_relabeling():
    ref = [seg(0, 3000, "A"), seg(3000, 5000, "B")]
    hyp = [seg(0, 3000, "S0"), seg(3000, 5000, "S0")]
    d = der_collar(ref, hyp)
    assert d["n_hyp_spk"] == 1 and d["miss"] == 0 and d["conf"] == pytest.approx(40.0)
    out, changed = relabel_uncertain(hyp, {0: A, 1: B}, margin=0.0)
    assert changed == [] and der_collar(ref, out) == d
    assert centroid_agreement(hyp, {0: A, 1: B})["n_labels_with_centroid"] == 1


def test_one_person_split_into_two_labels_stays_split_because_the_centroids_are_the_same_voice():
    ref = [seg(0, 3000, "A"), seg(3000, 5000, "A")]
    hyp = [seg(0, 3000, "S0"), seg(3000, 5000, "S1")]
    d = der_collar(ref, hyp)
    assert d["n_hyp_spk"] == 2 and d["miss"] == 0 and d["conf"] == pytest.approx(40.0)
    out, changed = relabel_uncertain(hyp, {0: A, 1: A}, margin=0.05)
    assert changed == [] and der_collar(ref, out)["n_hyp_spk"] == 2


def test_one_of_two_simultaneous_speakers_missing_is_a_miss_relabeling_cannot_add():
    ref = [seg(0, 2000, "A"), seg(0, 2000, "B"), seg(2000, 4000, "B")]
    hyp = [seg(0, 2000, "S0"), seg(2000, 4000, "S1")]
    d = der_collar(ref, hyp)
    assert d["n_hyp_spk"] == 2 and d["conf"] == 0 and d["miss"] == pytest.approx(33.33)
    out, changed = relabel_uncertain(hyp, {0: A, 1: B}, margin=0.05)
    assert changed == [] and der_collar(ref, out)["miss"] == d["miss"]


def test_leave_one_out_takes_the_segment_out_of_its_own_centroid():
    # segment 1 is labelled S0 but sounds like S1; with itself inside, S0's centroid leans toward it
    segs = [seg(0, 2000, "S0"), seg(2000, 4000, "S0"), seg(4000, 6000, "S1"), seg(6000, 8000, "S1"), seg(8000, 9000, "S2")]
    emb = {0: A, 1: B, 2: B, 3: B, 4: A}
    r = centroid_agreement(segs, emb, leave_one_out=True)
    assert r["n"] == 5 and r["no_own_centroid"] == 1       # S2 has a single segment: nothing left without it
    assert 1 in r["nearest_other"]


def test_activity_matches_the_scorer_frames():
    M, names = activity([seg(0, 15, "A")], 3)
    assert names == ["A"] and M[:, 0].tolist() == [True, True, False]
