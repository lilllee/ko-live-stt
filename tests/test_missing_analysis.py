import importlib.util
import os
import random

from common.textnorm import edit_distance

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("missing_analysis", os.path.join(ROOT, "scripts", "missing_analysis.py"))
ma = importlib.util.module_from_spec(spec); spec.loader.exec_module(ma)


def test_alignment_errors_equal_the_cer_edit_distance():
    rng = random.Random(1)
    for _ in range(200):
        a = "".join(rng.choice("가나다라마") for _ in range(rng.randint(0, 12)))
        b = "".join(rng.choice("가나다라마") for _ in range(rng.randint(0, 12)))
        ops = ma.align(a, b)
        assert sum(op != "eq" for op, _, _ in ops) == edit_distance(b, a)
        assert "".join(a[i] for op, i, _ in ops if i is not None) == a
        assert "".join(b[j] for op, _, j in ops if j is not None) == b


def test_deletion_runs_with_their_place_in_the_hypothesis():
    ops = ma.align("가나다라마바", "가마바")
    assert ma.deletion_runs(ops) == [{"i0": 1, "i1": 3, "j": 1}]


def test_two_separate_runs():
    ops = ma.align("가나다라마바사", "가다마사")
    runs = ma.deletion_runs(ops)
    assert [(r["i0"], r["i1"]) for r in runs] == [(1, 1), (3, 3), (5, 5)]


def flags(**on):
    base = {k: False for k in ("F_bracket", "F_dup", "F_nospeech", "C_gap", "C_dropped", "D_cut", "A", "B", "E")}
    base.update(on)
    return base


def test_class_priority_cheaper_causes_first():
    assert ma.classify(flags(A=True, D_cut=True)) == "D"
    assert ma.classify(flags(A=True, B=True)) == "A"
    assert ma.classify(flags(C_gap=True, A=True)) == "C"
    assert ma.classify(flags(F_bracket=True, C_gap=True)) == "F"
    assert ma.classify(flags(E=True)) == "E"
    assert ma.classify(flags()) == "G"
