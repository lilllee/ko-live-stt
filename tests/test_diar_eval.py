"""Speaker scores of scripts/diar_eval.py on hand-made timelines: the best one-to-one label mapping, DER-style
missed / false alarm / confusion over time with a collar, overlapped speech counted apart, unlabelled (미확인) speech."""
from scripts import diar_eval as de


def seg(a, b, spk):
    return {"start_ms": int(a * 1000), "end_ms": int(b * 1000), "speaker": spk}


def test_best_map_is_optimal_not_greedy():
    score = {("S1", "A"): 5, ("S1", "B"): 4, ("S2", "A"): 4, ("S2", "B"): 0, ("S3", "A"): 0, ("S3", "B"): 0}
    assert de.best_map(score, ["S1", "S2", "S3"], ["A", "B"]) == {"S1": "B", "S2": "A"}   # greedy would take S1-A


def test_best_map_falls_back_to_greedy_past_eight_labels():
    hs = [f"S{i}" for i in range(10)]
    score = {(h, "A"): i for i, h in enumerate(hs)}
    assert de.best_map(score, hs, ["A"]) == {"S9": "A"}


REF = [seg(0, 10, "A"), seg(10, 20, "B"), seg(4, 6, "B")]          # B talks over A at 4-6 s


def test_der_components_overlap_and_unknown_share():
    hyp = [seg(0, 10, "S1"), seg(10, 18, "S2"), seg(18, 20, None)]
    d = de.der(hyp, REF, collar_ms=0)
    assert d["mapping"] == {"S1": "A", "S2": "B"}
    assert (d["scored_s"], d["ref_speech_s"]) == (20.0, 22.0)
    assert (d["missed_s"], d["false_alarm_s"], d["confusion_s"]) == (2.0, 0.0, 2.0)
    assert d["der_pct"] == 18.18
    assert d["overlap"] == {"region_s": 2.0, "ref_speech_s": 4.0, "missed_s": 2.0, "false_alarm_s": 0.0,
                            "confusion_s": 0.0}
    assert d["unknown_label_pct"] == 10.0                     # 18-20 s of 20 s of reference speech has no label


def test_collar_removes_time_around_reference_boundaries():
    d = de.der([seg(0, 10, "S1"), seg(10, 20, "S2")], REF, collar_ms=250)
    assert d["scored_s"] == 18.0 and d["collar_ms"] == 250


def test_false_alarm_where_nobody_spoke():
    d = de.der([seg(0, 10, "S1"), seg(10, 20, "S2"), seg(25, 27, "S1")], REF, collar_ms=0)
    assert d["false_alarm_s"] == 2.0


def test_back_to_back_rows_of_one_speaker_get_no_collar_between_them():
    d = de.der([seg(0, 10, "S1"), seg(10, 20, "S2")], [seg(0, 5, "A"), seg(5, 10, "A"), seg(10, 20, "B")],
               collar_ms=250)
    assert d["scored_s"] == 19.0 and d["der_pct"] == 0.0               # collars at 0, 10 and 20 s only


def test_unknown_share_counts_scored_time_only():
    d = de.der([seg(0, 0.2, None), seg(0.2, 10, "S1")], [seg(0, 10, "A")], collar_ms=250)
    assert d["unknown_label_pct"] == 0.0                               # the 미확인 bit is inside the collar


def test_label_accuracy_with_many_live_labels_is_quick():
    import time
    ref = [seg(i, i + 1, "AB"[i % 2]) for i in range(12)]
    t = time.time()
    r = de.evaluate([seg(i, i + 1, f"S{i}") for i in range(12)], ref)
    assert r["label_accuracy"] == round(2 / 12, 3) and time.time() - t < 5
