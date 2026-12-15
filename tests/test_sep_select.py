"""Phase-3 task 4 helpers (scripts/sep_select.py): second-speaker probability over a word span, a numpy logistic
regression, picking a threshold / rule on the training videos only (most net fixed characters at >= 70 % precision,
nothing when no setting reaches it), leave-one-video-out folds and precision that is undefined when nothing is added;
extra per-group features joined by (gen, id) and an optional minimum on one of them in the rule grid."""
import numpy as np
import pytest

from scripts import sep_select as sel


def test_second_speaker_probability_is_the_mean_second_largest_over_the_span():
    P = np.zeros((10, 3), np.float32)
    P[:, 0] = 0.9
    P[2:4, 1] = [0.6, 0.2]                               # frames 2-3 = 160..320 ms
    assert sel.second_speaker(P, 160, 320) == {"p2_mean": 0.4, "p2_frac": 0.5}
    assert sel.second_speaker(P, 800, 800) == {"p2_mean": 0.0, "p2_frac": 0.0}   # empty span: one frame at 800 ms
    assert sel.second_speaker(P, 5000, 6000) == {"p2_mean": 0.0, "p2_frac": 0.0}  # past the end


def test_logistic_regression_separates_a_separable_feature():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(-2, 0.5, 50), rng.normal(2, 0.5, 50)][:, None]
    y = np.r_[np.zeros(50), np.ones(50)]
    m = sel.logreg_fit(x, y, l2=1.0)
    p = sel.logreg_predict(m, x)
    assert ((p > 0.5) == y).mean() >= 0.95


def test_threshold_maximises_net_fixed_characters_at_the_precision_floor():
    scores = np.array([0.9, 0.8, 0.7, 0.2])
    eq = np.array([5, 4, 0, 1])
    n = np.array([5, 5, 6, 4])
    thr = sel.pick_threshold(scores, eq, n, min_prec=0.7)
    assert thr == 0.8                                   # top two: 9/10 precise, net 2*9-10 = 8; adding 0.7 drops to 9/16
    assert sel.pick_threshold(scores, np.zeros(4), n, min_prec=0.7) == np.inf      # nothing is precise enough


def test_rule_is_picked_on_training_groups_by_the_same_objective():
    F = {"chars": np.array([1, 5, 6, 8]), "p2_mean": np.array([0.0, 0.6, 0.5, 0.1]),
         "other_share": np.zeros(4), "novel_share": np.zeros(4), "filler": np.zeros(4), "level_db": np.zeros(4)}
    eq, n = np.array([0, 5, 6, 1]), np.array([1, 5, 6, 8])
    rule = sel.pick_rule(F, eq, n, min_prec=0.7)
    keep = sel.apply_rule(rule, F)
    assert keep.tolist() == [False, True, True, False]


def test_folds_hold_out_each_video_once_and_precision_is_undefined_without_additions():
    assert sel.folds(["lz", "l7", "yeai"]) == [("lz", ["l7", "yeai"]), ("l7", ["lz", "yeai"]), ("yeai", ["lz", "l7"])]
    assert sel.precision(0, 0) is None and sel.precision(7, 10) == 70.0


def test_auc_and_top_share_precision():
    y = np.array([0, 0, 1, 1])
    assert sel.auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert sel.auc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert sel.auc(np.ones(4), y) == 0.5
    scores, eq, n = np.array([0.9, 0.8, 0.1, 0.05]), np.array([4, 0, 1, 0]), np.array([4, 4, 2, 2])
    assert sel.top_precision(scores, eq, n, share=0.5) == 50.0      # top two groups: 4 of 8 characters


def test_extra_features_are_joined_by_generation_and_group_id(tmp_path):
    p = tmp_path / "extra.csv"
    p.write_text("gen,id,conf_mean,conf_min\n"
                 "char1s,w_0_100:s1:0,-0.25,-0.5\n"
                 "word03,w_0_100:s1:0,-1.5,-2.0\n"
                 "char1s,w_0_100:s2:3,-0.01,-0.02\n", encoding="utf-8")
    cols, table = sel.load_extra(str(p))
    assert cols == ["conf_mean", "conf_min"]
    feats = [{"id": "w_0_100:s1:0", "chars": 3}, {"id": "w_0_100:s2:3", "chars": 1}]
    sel.join_extra(feats, table, "char1s")
    assert feats == [{"id": "w_0_100:s1:0", "chars": 3, "conf_mean": -0.25, "conf_min": -0.5},
                     {"id": "w_0_100:s2:3", "chars": 1, "conf_mean": -0.01, "conf_min": -0.02}]
    with pytest.raises(KeyError):                         # a group without the extra columns is an error, not a gap
        sel.join_extra([{"id": "w_0_100:s2:3"}], table, "word03")


def test_rule_min_on_an_extra_feature_is_searched_like_the_other_thresholds():
    F = {"chars": np.array([5, 5, 5, 5]), "p2_mean": np.zeros(4), "other_share": np.zeros(4),
         "novel_share": np.zeros(4), "filler": np.zeros(4), "level_db": np.zeros(4),
         "conf_mean": np.array([-0.01, -0.02, -0.9, -1.2])}
    eq, n = np.array([5, 4, 0, 1]), np.array([5, 5, 5, 5])
    assert sel.pick_rule(F, eq, n, min_prec=0.7) is None                       # without it nothing reaches 70 %
    grid = {**sel.RULE_GRID, "min:conf_mean": [-99.0, -0.5]}
    rule = sel.pick_rule(F, eq, n, min_prec=0.7, grid=grid)
    assert rule["min:conf_mean"] == -0.5
    assert sel.apply_rule(rule, F).tolist() == [True, True, False, False]
