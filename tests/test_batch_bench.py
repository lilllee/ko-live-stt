"""Phase-3 partial batching micro benchmark (scripts/batch_bench.py): the torch-free helpers — length buckets,
padding ratio, seeded length drawing, segment picking, weighted percentiles, the summary and the refusal check."""
import json
import random

import pytest

from scripts import batch_bench as bb


def test_bucket_upper_bounds_are_inclusive():
    assert [bb.bucket_of(x) for x in (0.5, 2.0, 2.001, 4.0, 7.9, 8.0, 12.0, 12.5, 15.0, 15.01, 40.0)] == \
        [0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 5]
    assert [bb.bucket_label(i) for i in range(6)] == ["(0,2]", "(2,4]", "(4,8]", "(8,12]", "(12,15]", ">15"]


def test_padding_ratio():
    assert bb.padding_ratio([16000]) == 0.0
    assert bb.padding_ratio([3, 3, 3]) == 0.0
    assert bb.padding_ratio([1, 3]) == pytest.approx(1 / 3)
    assert bb.padding_ratio([1, 2, 4, 8]) == pytest.approx(1 - 15 / 32)


def test_draw_lengths_is_seeded_and_stays_in_its_bucket():
    pool = [1.0, 1.5, 3.0, 5.0, 6.0, 9.0, 13.0, 14.9]
    a = bb.draw_lengths(pool, 50, random.Random("0:4:none:None"))
    assert a == bb.draw_lengths(pool, 50, random.Random("0:4:none:None"))
    assert len(a) == 50 and set(a) <= set(pool)
    b = bb.draw_lengths(pool, 20, random.Random(1), bucket=2)
    assert set(b) <= {5.0, 6.0} and len(b) == 20
    with pytest.raises(ValueError):
        bb.draw_lengths(pool, 1, random.Random(1), bucket=5)              # nothing above 15 s


def test_partial_lengths_reads_only_partials(tmp_path):
    p = tmp_path / "fresh_n6_r1.json"
    p.write_text(json.dumps({"calls": [{"kind": "partial", "audio_s": 1.2}, {"kind": "final", "audio_s": 9.0},
                                       {"kind": "partial", "audio_s": 3.4, "cancelled": True}]}))
    assert bb.partial_lengths([str(p)]) == [1.2, 3.4]


def test_pick_segments_prefers_long_utterances_and_stays_inside_the_clip():
    sr = bb.SR
    onsets = [{"src": "a", "start": 0, "dur": 2 * sr, "limit": 180 * sr},
              {"src": "a", "start": 10 * sr, "dur": 9 * sr, "limit": 180 * sr},
              {"src": "b", "start": 178 * sr, "dur": 9 * sr, "limit": 180 * sr},          # would cross the clip end
              {"src": "b", "start": 20 * sr, "dur": 3 * sr, "limit": 180 * sr}]
    rng = random.Random(0)
    for _ in range(20):
        (o,) = bb.pick_segments([8 * sr], onsets, rng)
        assert (o["src"], o["start"]) == ("a", 10 * sr)                  # the only utterance >= 8 s that fits
    two = bb.pick_segments([8 * sr, 8 * sr], onsets, rng)
    assert two[0]["start"] != two[1]["start"] or two[0]["src"] != two[1]["src"]      # no repeat inside a batch
    with pytest.raises(ValueError):
        bb.pick_segments([200 * sr], onsets, rng)


def test_weighted_percentile():
    assert bb.wpct([5, 1, 3, 2, 4], [1] * 5, 50) == 3
    assert bb.wpct([1, 2, 3, 4, 100], [1] * 5, 95) == 100
    assert bb.wpct([10, 20], [9, 1], 50) == 10 and bb.wpct([10, 20], [1, 9], 50) == 20


def _batch(gen, singles, weight=1.0, exact=1, cpu=False):
    return {"weight": weight, "cpu_fallback": cpu, "gen_ms": gen, "pre_ms": 10.0, "post_ms": 1.0, "padding": 0.25,
            "peak_alloc_gb": 4.2, "input_device": "cuda:0",
            "members": [{"single_gen_ms": s, "single_pre_ms": 5.0, "single_post_ms": 0.5, "exact": exact,
                         "errors": 1 - exact, "ref_chars": 10, "empty_single": 0, "empty_batch": 0} for s in singles]}


def test_summary_amortises_and_drops_cpu_batches():
    s = bb.summarize([_batch(200.0, [150.0, 150.0]), _batch(100.0, [100.0, 100.0], exact=0),
                      _batch(1.0, [1.0, 1.0], cpu=True)])
    assert s["n_batches"] == 2 and s["cpu_fallback_excluded"] == 1 and s["n_items"] == 4
    assert s["amortised_gen_ms_per_item"] == 75.0 and s["single_gen_ms_per_item"] == 125.0
    assert s["speedup_gen"] == round(125 / 75, 2)
    assert s["exact_match_pct"] == 50.0 and s["cer_batch_vs_single_pct"] == 5.0
    w = bb.summarize([_batch(200.0, [150.0, 150.0], weight=3.0), _batch(100.0, [100.0, 100.0], weight=1.0)])
    assert w["batch_gen_ms"]["mean"] == 175.0 and w["batch_gen_ms"]["p50"] == 200.0


def test_refuses_out_dir_with_results(tmp_path):
    assert bb.existing_outputs(str(tmp_path)) == []
    (tmp_path / "bench.json").write_text("{}")
    assert bb.existing_outputs(str(tmp_path)) == ["bench.json"]
