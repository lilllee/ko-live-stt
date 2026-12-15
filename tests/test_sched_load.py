"""Phase-3 scheduler load test summary (scripts/sched_load.py): pools raw values across repetitions per condition,
splits final / partial queueing, counts dropped partials, lock occupancy and phases, scores each clip against its
subtitles and flags finals that look like another clip's speech."""
import pytest
import json
import os

from scripts import sched_load

VTT = """WEBVTT

00:00:01.000 --> 00:00:03.000
오늘 회의를 시작하겠습니다

00:00:04.000 --> 00:00:06.000
예산 이야기를 먼저 하죠

00:00:12.000 --> 00:00:14.000
다음 조각의 말입니다
"""


def _cfg(tmp_path):
    vtt = tmp_path / "a.vtt"
    vtt.write_text(VTT, encoding="utf-8")
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps([{"name": "lz", "vtt": str(vtt), "from_s": 0, "to_s": 600}]), encoding="utf-8")
    return str(cfg)


def _client(text, finals, **kw):
    c = {"clip": "lz_0.wav", "text": text, "final_texts": [[0, t] for t in finals], "speech_end_to_final_list": [500],
         "end_to_final_list": [300], "label_delay_list": [10], "label_pairs": [{"speech_end_to_label_ms": 510}],
         "reconnects": 0, "audio_s": 10.0, "n_original_finals": 2, "final_utt_list": [0, 1],
         "final_integrity": {"n": 2, "missing": 0, "duplicates": 0, "inversions": 0}, "n_partials": 4,
         "late_partials": 0, "partial_gap_list": [1000, 1200], "partial_first_list": [1100], "partial_lag_list": [200]}
    c.update(kw)
    return c


def _calls(t0):
    p = {"kind": "partial", "sched": "fresh", "audio_s": 3.0, "pre_ms": 2.0, "xfer_ms": 0.5, "gen_ms": 150.0,
         "post_ms": 1.0, "wait_ms": 100.0, "run_ms": 151.0, "req_ms": 103.0}
    return [p, {**p, "wait_ms": 300.0},
            {"kind": "partial", "sched": "fresh", "audio_s": 3.0, "pre_ms": 2.0, "xfer_ms": 0.5, "wait_ms": 50.0,
             "run_ms": 0.0, "cancelled": True},
            {**p, "kind": "final", "gen_ms": 250.0, "run_ms": 250.0, "wait_ms": 20.0, "req_ms": 400.0},
            {"kind": "interval", "level_s": 1.5, "ewma_ms": 600.0, "reason": "up", "unix": t0 + 1}]


def _run(d, rep, clients, t0=100.0):
    rec = {"mode": "fresh", "sched": "fresh", "streams": 1, "rep": rep, "t0": t0, "t1": t0 + 10.0, "clients": clients,
           "calls": _calls(t0), "gpu_util": [[t0 + 1, 50.0]], "gpu_mem_mib": [],
           "cohere_stats": {"torch_peak_allocated_gb": 5.0, "torch_reserved_gb": 6.0, "system_used_gb": 40.0}}
    with open(os.path.join(d, "runs", f"fresh_n1_r{rep}.json"), "w") as f:
        json.dump(rec, f)


def test_summary_per_condition(tmp_path):
    os.makedirs(tmp_path / "runs")
    good = "오늘 회의를 시작하겠습니다 예산 이야기를 먼저 하죠"
    _run(str(tmp_path), 1, [_client(good, ["오늘 회의를 시작하겠습니다", "예산 이야기를 먼저 하죠"])])
    _run(str(tmp_path), 2, [_client(good + " 하죠", ["오늘 회의를 시작하겠습니다"], partial_gap_list=[3000],
                                    final_integrity={"n": 3, "missing": 1, "duplicates": 1, "inversions": 0})])
    s = sched_load.summary(str(tmp_path), cfg_path=_cfg(tmp_path), clip_s=10)["fresh_n1"]
    assert s["reps"] == 2
    assert s["final_wait_ms"]["p50"] == 20.0 and s["final_req_ms"]["p50"] == 400.0
    assert s["partial_wait_ms"]["n"] == 4                         # the dropped partial's wait is not a queue time
    assert s["partial_drop_rate"] == round(2 / 6, 3)
    assert s["partial_gap_ms"]["max"] == 3000 and s["partial_gap_ms"]["n"] == 3
    assert s["integrity"] == {"missing": 1, "duplicates": 1, "inversions": 0, "late_partials": 0, "mixing_suspects": 0,
                              "client_errors": 0, "reconnects": 0}
    ref_chars = sched_load.score_text("오늘 회의를 시작하겠습니다 예산 이야기를 먼저 하죠", "")["ref_chars"]
    assert s["cer"]["total"]["cer"] > 0 and s["cer"]["per_video"]["lz"]["ref_chars"] == 2 * ref_chars == 44
    assert s["lock_occupancy"] == round((151 * 2 + 250) / 1000 / 10.0, 3)
    assert s["phases_ms"]["pre_ms"]["n"] == 8 and s["batch_size_max"] == 1
    assert s["interval_changes"] == 2 and s["cohere_peak_allocated_gb"] == 5.0
    assert [r["rep"] for r in s["per_rep"]] == [1, 2]
    assert (tmp_path / "summary.md").exists()


def test_mixing_suspect_is_a_final_that_matches_another_clip_not_its_own():
    own = "오늘회의를시작하겠습니다예산이야기를먼저하죠"
    other = "점심메뉴는김치찌개로정했습니다맛있게드세요"
    texts = ["오늘 회의를 시작하겠습니다", "점심 메뉴는 김치찌개로 정했습니다", "네"]
    assert sched_load.mixing_suspects(texts, own, [other]) == ["점심 메뉴는 김치찌개로 정했습니다"]
    assert sched_load.mixing_suspects(texts, own, []) == []     # nothing streamed alongside: nothing to mix with


def test_a_condition_name_carries_the_partial_batching_setting():
    from scripts.sched_load import cond_env
    assert cond_env("fresh") == ("fresh", "")
    assert cond_env("fresh@b4") == ("fresh", "max=4")
    assert cond_env("fresh@b4w10k") == ("fresh", "max=4,wait=10,buckets=2/4/8/12/15")
    assert cond_env("adapt@b8w40") == ("adapt", "max=8,wait=40")
    for bad in ("fresh@x4", "fresh@b4w", "base@b4", "fast"):
        with pytest.raises(SystemExit):
            cond_env(bad)


def test_riders_and_time_given_to_a_final_are_not_gpu_time(tmp_path):
    """Partial batching: a rider's run_ms is its wait for the leader's call, and a leader that gave way to a final
    did not hold the GPU for yield_ms of its run."""
    os.makedirs(tmp_path / "runs")
    _run(str(tmp_path), 1, [_client("가", ["가"])])
    p = os.path.join(tmp_path, "runs", "fresh_n1_r1.json")
    rec = json.load(open(p))
    rec["calls"] = [{"kind": "partial", "audio_s": 1.0, "wait_ms": 0.0, "run_ms": 500.0, "yield_ms": 200.0, "batch": 2,
                     "gen_ms": 290.0},
                    {"kind": "partial", "audio_s": 1.0, "wait_ms": 10.0, "run_ms": 480.0, "rider": True, "batch": 2},
                    {"kind": "final", "audio_s": 2.0, "wait_ms": 5.0, "run_ms": 200.0, "gen_ms": 190.0}]
    json.dump(rec, open(p, "w"))
    s = sched_load.summary(str(tmp_path), cfg_path=_cfg(tmp_path), clip_s=10)["fresh_n1"]
    assert s["lock_occupancy"] == round((300 + 200) / 1000 / 10.0, 3)


def test_an_empty_batching_suffix_is_refused():
    with pytest.raises(SystemExit):
        sched_load.cond_env("fresh@")
