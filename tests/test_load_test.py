import json
import os

from scripts import load_test


def _run(d, rep, e2f, labels, pairs, calls, util, t0=100.0, t1=200.0):
    rec = {"mode": "words", "streams": 1, "rep": rep, "t0": t0, "t1": t1,
           "clients": [{"clip": "lz_0.wav", "speech_end_to_final_list": e2f, "label_delay_list": labels,
                        "label_pairs": [{"speech_end_to_label_ms": x} for x in pairs], "reconnects": 0,
                        "extra_asr_calls": 0, "n_original_finals": len(e2f), "audio_s": 180.0}],
           "calls": calls, "gpu_util": util, "gpu_mem_mib": [[150.0, {"cohere": 6000.0, "diar": 1800.0}]],
           "cohere_stats": {"torch_peak_allocated_gb": 5.1}}
    with open(os.path.join(d, "runs", f"words_n1_r{rep}.json"), "w") as f:
        json.dump(rec, f)


def test_summary_pools_raw_values_across_repetitions(tmp_path):
    os.makedirs(tmp_path / "runs")
    call = {"kind": "partial", "audio_s": 4.0, "wait_ms": 10.0, "run_ms": 100.0}
    _run(str(tmp_path), 1, [100, 200], [50], [300], [call, {**call, "kind": "final"}], [[150.0, 40.0], [250.0, 99.0]])
    _run(str(tmp_path), 2, [300, 400], [70], [500], [call], [[150.0, 60.0]])
    s = load_test.summary(str(tmp_path))["words_n1"]
    assert s["reps"] == 2
    assert s["speech_end_to_final_ms"] == {"p50": 300, "p95": 400, "n": 4}       # pooled, not averaged per run
    assert s["speech_end_to_label_ms"]["n"] == 2 and s["final_to_label_ms"]["p50"] == 70
    assert [r["e2f_p50"] for r in s["per_rep"]] == [200, 400]
    assert s["asr_calls"]["partial"]["calls_per_run"] == 1.0 and s["asr_calls"]["final"]["calls_per_run"] == 0.5
    assert s["asr_calls"]["partial"]["calls_per_stream_min"] == round(2 / 6, 1)
    assert s["gpu_util_pct"]["mean"] == 50.0                                        # the sample after t1 is ignored
    assert s["gpu_mem_max_mib"] == {"cohere": 6000.0, "diar": 1800.0}
    assert (tmp_path / "summary.md").exists()
