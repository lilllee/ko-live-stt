from server.mvp.speakers import SpeakerTimeline


def onehot(spk):
    p = [0.0] * 4
    if spk is not None:
        p[spk] = 0.9
    return p


def tl_from(runs, start_ms=0):
    """runs = [(speaker or None, ms), ...] -> timeline with 80 ms frames."""
    t = SpeakerTimeline()
    frames = []
    for spk, ms in runs:
        frames += [onehot(spk)] * (ms // 80)
    t.add(start_ms, frames)
    return t


def test_label_majority():
    t = tl_from([(0, 800), (1, 240)])
    assert t.label(0, 1040) == "S1"


def test_label_none_when_silent():
    t = tl_from([(None, 800)])
    assert t.label(0, 800) is None


def test_below_threshold_is_silence():
    t = SpeakerTimeline()
    t.add(0, [[0.4, 0.3, 0, 0]] * 5)
    assert t.speaker_at(100) is None


def test_change_point_detected():
    t = tl_from([(0, 1600), (1, 800)])
    assert t.change_points(0, 2400) == [1600]


def test_short_interjection_ignored():
    t = tl_from([(0, 800), (1, 240), (0, 800)])
    assert t.change_points(0, 1840) == []


def test_three_turns():
    t = tl_from([(0, 800), (1, 800), (0, 800)])
    assert t.change_points(0, 2400) == [800, 1600]


def test_silence_between_turns_is_skipped():
    t = tl_from([(0, 800), (None, 400), (1, 800)])
    assert t.change_points(0, 2000) == [1200]


def test_short_first_run_is_not_a_boundary():
    t = tl_from([(1, 160), (0, 1600)])
    assert t.change_points(0, 1760) == []


def test_covered_ms_and_offset():
    t = tl_from([(0, 800)], start_ms=1000)
    assert t.covered_ms == 1800
    assert t.speaker_at(1100) == 0 and t.speaker_at(500) is None
    t.add(1800, [onehot(1)] * 2)
    assert t.covered_ms == 1960


def test_full_probabilities_are_kept():
    """The top speaker of a frame is still derived, but every speaker's probability stays available (overlap)."""
    t = SpeakerTimeline()
    t.add(0, [[0.9, 0.7, 0.0, 0.0], [0.2, 0.8, 0.0, 0.0]])
    assert t.probs_at(0) == [0.9, 0.7, 0.0, 0.0]
    assert t.probs_at(80) == [0.2, 0.8, 0.0, 0.0]
    assert t.speaker_at(0) == 0 and t.speaker_at(80) == 1
    assert t.probs_at(160) is None


def test_mean_probs_over_a_span():
    t = SpeakerTimeline()
    t.add(0, [[0.9, 0.1, 0.0, 0.0]] * 2 + [[0.1, 0.9, 0.0, 0.0]] * 2)
    m = t.mean_probs(0, 320)
    assert [round(x, 6) for x in m] == [0.5, 0.5, 0.0, 0.0]
    assert [round(x, 6) for x in t.mean_probs(160, 320)] == [0.1, 0.9, 0.0, 0.0]
    assert t.mean_probs(1000, 1200) is None          # not covered by the timeline yet
