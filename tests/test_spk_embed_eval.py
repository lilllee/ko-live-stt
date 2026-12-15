"""Pure parts of scripts/spk_embed_eval.py (ReDimNet2 speaker-embedding evaluation): numpy only."""
import numpy as np
import pytest

from scripts.spk_embed_eval import (solo_segments, solo_pieces, centered_windows, pair_scores, roc_auc, eer, far_frr,
                                    der_collar, relabel_uncertain, time_split)


def seg(s, e, spk):
    return {"start_ms": s, "end_ms": e, "speaker": spk}


def test_solo_segments_keeps_only_the_parts_no_other_speaker_covers():
    truth = [seg(0, 1000, "A"), seg(900, 2000, "B"), seg(3000, 4000, "A"), seg(3000, 4000, "A")]
    out = solo_segments(truth)
    assert out == [seg(0, 900, "A"), seg(1000, 2000, "B"), seg(3000, 4000, "A"), seg(3000, 4000, "A")]


def test_solo_segments_splits_around_an_interruption_and_drops_tiny_pieces():
    truth = [seg(0, 5000, "A"), seg(2000, 2500, "B"), seg(4950, 6000, "C")]
    out = solo_segments(truth, min_ms=100)
    # B talks entirely inside A's turn: that stretch is two-speaker audio and belongs to neither
    assert out == [seg(0, 2000, "A"), seg(2500, 4950, "A"), seg(5000, 6000, "C")]


def test_centered_windows_one_per_long_enough_segment():
    segs = [seg(0, 3000, "A"), seg(5000, 5900, "B")]
    w = centered_windows(segs, 2000)
    assert w == [{"start_ms": 500, "end_ms": 2500, "speaker": "A", "seg": 0}]   # the 0.9 s one is missing, not padded


def test_pair_scores_splits_same_and_different_speaker_pairs():
    E = np.eye(3)
    same, diff = pair_scores(E, ["A", "A", "B"])
    assert len(same) == 1 and len(diff) == 2
    assert same[0] == pytest.approx(0.0)


def test_roc_auc_and_eer_on_separable_scores():
    same, diff = np.array([0.8, 0.9, 0.7]), np.array([0.1, 0.2, 0.3])
    assert roc_auc(same, diff) == 1.0
    e, thr = eer(same, diff)
    assert e == 0.0 and 0.3 < thr <= 0.7


def test_eer_half_when_scores_are_identical():
    e, _ = eer(np.array([0.5, 0.5]), np.array([0.5, 0.5]))
    assert e == pytest.approx(0.5)


def test_far_frr_at_threshold():
    far, frr = far_frr(np.array([0.9, 0.4]), np.array([0.1, 0.6]), 0.5)
    assert far == 0.5 and frr == 0.5


def test_der_collar_ignores_frames_near_reference_boundaries():
    ref = [seg(0, 1000, "A")]
    hyp = [seg(0, 1200, "X")]                     # 200 ms of false alarm right after the boundary
    assert der_collar(ref, hyp, 0)["fa"] > 0
    assert der_collar(ref, hyp, 250)["fa"] == 0.0
    assert der_collar(ref, hyp, 0)["conf"] == 0.0


def test_relabel_uncertain_moves_only_clear_cases_and_keeps_short_ones():
    segs = [seg(0, 3000, "S0"), seg(3000, 6000, "S1"), seg(6000, 9000, "S0"), seg(9000, 9400, "S0")]
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    emb = {0: a, 1: b, 2: b, 3: None}             # segment 2 sounds like S1; segment 3 is too short (no embedding)
    out, changed = relabel_uncertain(segs, emb, margin=0.2, min_ms=1000)
    assert [s["speaker"] for s in out] == ["S0", "S1", "S1", "S0"]
    assert changed == [2]


def test_time_split_halves_by_time_not_by_count():
    segs = [seg(0, 1000, "A"), seg(1000, 2000, "A"), seg(9000, 10000, "B")]
    dev, ev = time_split(segs, 10000)
    assert len(dev) == 2 and len(ev) == 1


def test_solo_pieces_keeps_the_origin_index_of_each_piece():
    segs = [seg(0, 5000, "S0"), seg(2000, 2500, "S1"), seg(7000, 8000, "S1")]
    assert solo_pieces(segs, min_ms=100) == [(0, 0, 2000), (0, 2500, 5000), (2, 7000, 8000)]
