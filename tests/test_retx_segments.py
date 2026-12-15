import numpy as np

from scripts.retx_eval import F, SR, segments

FPS = SR / F


def probs_from(pattern):
    """pattern: [(seconds, prob)] -> per-frame probabilities."""
    return np.concatenate([np.full(int(s * FPS), p) for s, p in pattern])


def test_cuts_at_longest_pause_inside_window():
    # pauses inside the 6-12 s window: 0.2 s at 7.0 s and 0.6 s at 10.2 s -> the longer one
    p = probs_from([(7, 0.9), (0.2, 0.1), (3, 0.9), (0.6, 0.1), (5, 0.9), (0.3, 0.1), (8, 0.9)])
    segs = segments(p, max_s=12)
    first_end = segs[0][1] / SR
    assert 10.2 < first_end < 10.8
    assert all((b - a) / SR <= 12.3 for a, b in segs)
    assert segs[-1][1] / SR >= len(p) / FPS - 0.1


def test_no_pause_still_capped():
    segs = segments(probs_from([(40, 0.9)]), max_s=20)
    assert len(segs) >= 2 and all((b - a) / SR <= 20.3 for a, b in segs)


def test_leading_silence_skipped():
    segs = segments(probs_from([(5, 0.05), (3, 0.9), (2, 0.05)]), max_s=20)
    assert len(segs) == 1 and 4.7 <= segs[0][0] / SR <= 4.9
