"""scripts/sched_compare.py: tail latency, partial-display stalls, per-stream spread and the anatomy of a final's wait."""
from scripts.sched_compare import lock_spans, pctl, stream_row, wait_breakdown


def call(kind, t_end_lock, run_ms, wait_ms, post_ms=0.0, **kw):
    return {"kind": kind, "t": t_end_lock + post_ms / 1000, "run_ms": run_ms, "wait_ms": wait_ms, "post_ms": post_ms,
            **kw}


def test_pctl_nearest_rank_and_empty():
    xs = list(range(1, 101))
    assert pctl(xs, 50) == 50 and pctl(xs, 95) == 95 and pctl(xs, 99) == 99 and pctl(xs, 100) == 100
    assert pctl([], 95) is None


def test_lock_spans_from_end_time_post_and_run():
    (s,) = lock_spans([call("final", 10.0, 200.0, 50.0, post_ms=30.0)])
    assert abs(s["grant"] - 9.8) < 1e-9 and abs(s["release"] - 10.0) < 1e-9 and abs(s["req"] - 9.75) < 1e-9


def test_final_wait_split_into_running_partial_and_finals_ahead():
    # a partial holds the lock 0.0-0.6; final A asks at 0.1, final B at 0.2; A runs 0.6-0.9, B 0.9-1.2
    calls = [call("partial", 0.6, 600.0, 0.0),
             call("final", 0.9, 300.0, 500.0),
             call("final", 1.2, 300.0, 700.0)]
    a, b = wait_breakdown(calls)
    assert abs(a["running_partial_ms"] - 500) < 1e-6 and a["finals_ahead_ms"] == 0 and a["partials_ahead_ms"] == 0
    assert abs(b["running_partial_ms"] - 400) < 1e-6 and abs(b["finals_ahead_ms"] - 300) < 1e-6


def test_partial_started_after_the_request_counts_as_partial_ahead():
    # base (no priority): the final asks at 0.05 but a partial queued earlier runs 0.1-0.4 before it
    calls = [call("partial", 0.1, 100.0, 0.0), call("partial", 0.4, 300.0, 50.0), call("final", 0.7, 300.0, 350.0)]
    (f,) = wait_breakdown(calls)
    assert abs(f["running_partial_ms"] - 50) < 1e-6 and abs(f["partials_ahead_ms"] - 300) < 1e-6


def test_stream_row_counts_long_partial_stalls_and_tails():
    c = {"clip": "lz_0", "audio_s": 180.0, "n_partials": 90,
         "end_to_final_list": [100.0] * 98 + [900.0, 2000.0],
         "speech_end_to_final_list": [800.0] * 99 + [2700.0],
         "partial_gap_list": [1000.0] * 50 + [3000.0, 4500.0],
         "partial_first_list": [1100.0, 3200.0]}
    r = stream_row(c)
    assert r["e2f_p99"] == 900.0 and r["e2f_max"] == 2000.0 and r["vad_e2f_max"] == 2700.0
    assert r["stalls_3s"] == 2 and r["first_3s"] == 1 and r["gap_max"] == 4500.0
    assert abs(r["partials_per_min"] - 30.0) < 1e-9


def test_final_wait_outside_the_gate_is_request_to_grant_minus_gate_wait():
    """prio: a final first waits for its own connection's queued partial (outside the GPU gate), so its gate wait
    alone understates what the user waits; req_ms (session request -> grant) shows it."""
    from scripts.sched_compare import cond_stats
    run = {"t0": 0.0, "t1": 10.0,
           "clients": [{"clip": "a", "audio_s": 10.0, "n_partials": 5, "end_to_final_list": [500.0],
                        "speech_end_to_final_list": [700.0], "partial_gap_list": [], "partial_first_list": []}],
           "calls": [call("final", 2.0, 300.0, 100.0, req_ms=900.0, pre_ms=20.0, xfer_ms=5.0)]}
    s = cond_stats([run])
    assert s["final_req"]["p50"] == 900.0 and s["outside_gate"]["p50"] == 800.0


# ---- partial batching (task 3): riders ride on the leader's GPU call


def test_riders_are_not_gpu_spans_and_batch_stats_count_them_as_partials():
    from scripts.sched_compare import batch_stats, run_stats
    calls = [call("partial", 10.0, 300.0, 0.0, batch=3, pad=0.2, gen_ms=280.0, pre_ms=5.0, pre_in_ms=12.0,
                  post_in_ms=1.0, audio_s=1.0),
             call("partial", 10.0, 290.0, 10.0, rider=True, batch=3, audio_s=1.2, pre_ms=6.0),
             call("partial", 10.0, 290.0, 10.0, rider=True, batch=3, audio_s=1.4, pre_ms=6.0),
             call("partial", 11.0, 100.0, 0.0, gen_ms=90.0, pre_ms=5.0, post_ms=0.1, audio_s=2.0),
             call("final", 12.0, 200.0, 0.0, gen_ms=190.0, pre_ms=8.0, post_ms=3.0, audio_s=3.0)]
    assert len(lock_spans(calls)) == 3
    run = {"t0": 0.0, "t1": 20.0, "calls": calls, "clients": []}
    r = run_stats(run)
    assert abs(r["lock_occupancy"] - 0.6 / 20) < 1e-9 and abs(r["partial_calls_per_s"] - 4 / 20) < 1e-9
    assert abs(r["gpu_partial_calls_per_s"] - 2 / 20) < 1e-9 and len(r["partials"]) == 2
    b = batch_stats([run])
    assert b["mean_batch"] == 2.0 and b["batched_share"] == 0.75 and b["pad"]["p50"] == 0.2
    assert b["gpu_s_per_min"] == (280 + 90 + 190) / 1000 / 20 * 60
    assert b["pre_ms"]["n"] == 5 and b["pre_in_ms"]["p50"] == 12.0


def test_final_texts_of_two_conditions_matched_per_clip_and_utterance():
    from scripts.sched_compare import final_match
    a = {("fresh", 3): [{"rep": 1, "clients": [{"clip": "x.wav", "final_texts": [[0, "가 나"], [1, "다"], [2, "라"]]}]}]}
    b = {("fresh@b4", 3): [{"rep": 1, "clients": [{"clip": "x.wav", "final_texts": [[0, "가 나"], [1, "다라"], [3, "마"]]}]}]}
    m = final_match(a[("fresh", 3)], b[("fresh@b4", 3)])
    assert m == {"utts_a": 3, "utts_b": 3, "common": 2, "same_text": 1, "same_pct": 50.0}


def test_a_leader_that_gave_way_holds_the_lock_only_after_it():
    (s,) = lock_spans([call("partial", 10.0, 500.0, 0.0, yield_ms=200.0, batch=2)])
    assert abs(s["grant"] - 9.7) < 1e-9 and abs(s["req"] - 9.5) < 1e-9 and s["run_ms"] == 300.0
