"""scripts/meeting_run.py without servers: chunk cuts on the scoring-window grid, defaults, the manifest entry that
scripts/meeting_eval.py scores, and never overwriting an earlier run."""
import json
import os

import numpy as np
import pytest

from scripts import meeting_run as mr

FPS = mr.SR / mr.FRAME


def probs_from(pattern):
    """pattern: [(seconds, prob)] -> per-frame speech probabilities."""
    return np.concatenate([np.full(int(s * FPS), p) for s, p in pattern])


def test_grid_cut_at_the_longest_pause_near_each_window_boundary():
    p = probs_from([(58.0, 0.9), (0.3, 0.1), (2.2, 0.9), (0.8, 0.1), (40.0, 0.9)])   # pauses at 58.0 s and 60.5 s
    (cut,) = mr.grid_cuts(p, win_s=60.0, search_s=3.0)
    assert 60.5 < cut / FPS < 61.3


def test_grid_cut_without_a_pause_takes_the_least_speech_like_frame():
    p = probs_from([(70.0, 0.9)])
    p[int(59.0 * FPS)] = 0.6
    assert mr.grid_cuts(p) == [int(59.0 * FPS)]


def test_chunks_are_short_and_cut_near_each_window_edge():
    pytest.importorskip("httpx")                       # scripts/retx_eval.py (segments) imports it
    p = probs_from([(61.0, 0.9), (0.5, 0.1), (68.5, 0.9)])     # one pause, 1 s after the 60 s edge
    spans = mr.chunk_spans(p, max_s=28.0)
    assert all((b - a) / mr.SR <= 28.0 for a, b in spans)
    for edge in (60, 120):
        e = edge * mr.SR
        assert all(b <= e + 3 * mr.SR or a >= e - 3 * mr.SR for a, b in spans)   # at most 3 s across an edge
    assert any(abs(b / mr.SR - 61.25) < 0.3 for a, b in spans)                    # the cut is at the pause
    assert spans[0][0] == 0 and spans[-1][1] >= int(129.9 * mr.SR)


def test_missing_explicit_terms_file_fails_at_start(tmp_path):
    with pytest.raises(SystemExit):
        mr.parse_args([str(tmp_path / "audio.wav"), str(tmp_path / "out"), "--models", "cohere",
                       "--terms", str(tmp_path / "nope.tsv")])


def test_defaults_come_from_the_meeting_folder(tmp_path):
    d = tmp_path / "m7"
    d.mkdir()
    (d / "terms.tsv").write_text("예산안\tterm\n", encoding="utf-8")
    a = mr.parse_args([str(d / "audio.wav"), str(tmp_path / "out"), "--models", "cohere"])
    assert a.name == "m7" and a.ref == str(d / "ref.tsv") and a.terms == str(d / "terms.tsv")
    assert a.modes == ["offline", "live"] and a.diar_models == ["cohere"] and a.max_s == 28.0
    b = mr.parse_args([str(tmp_path / "x" / "audio.wav"), str(tmp_path / "out"), "--models", "cohere"])
    assert b.terms is None


def test_entry_is_what_meeting_eval_scores(tmp_path):
    pytest.importorskip("kocer")
    from scripts import meeting_eval as me
    ref = tmp_path / "ref.tsv"
    ref.write_text("speaker\tstart_s\tend_s\ttext\tnote\nA\t0\t3\t세 명이 와요\t\n", encoding="utf-8")
    rows = [{"start_ms": 0, "end_ms": 3000, "text": "3명이 와요", "speaker": None}]
    hyp = mr.write_rows(str(tmp_path), "cohere", "offline", rows)
    e = mr.entry("m1", "eval", str(ref), None, "cohere", "offline", hyp)
    assert e == {"name": "m1", "split": "eval", "ref": str(ref), "model": "cohere", "mode": "offline",
                 "hyp_rows": hyp}
    r = me.score_meeting(e)
    assert r["model"] == "cohere" and r["numbers"]["recall_pct"] == 100.0     # 3명 = 세 명 (CER counts it: 삼 != 세)
    with open(hyp, encoding="utf-8") as f:
        assert json.load(f) == rows


def test_refuses_an_out_dir_with_an_earlier_manifest(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "manifest.json").write_text("[]")
    with pytest.raises(SystemExit):
        mr.main([str(tmp_path / "audio.wav"), str(out), "--models", "cohere"])
    assert os.listdir(out) == ["manifest.json"]
