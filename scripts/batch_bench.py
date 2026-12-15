"""Phase-3 task 3 micro benchmark: dynamic partial batching for Cohere Transcribe 2.0 (GPU; run with envs/cohere, it
loads its own copy of the model, ~5 GB, next to the resident worker).

  envs/cohere/bin/python scripts/batch_bench.py OUT_DIR [--batches 24] [--seed 0] [--budget-min 15]

Partials are re-decodes of "the utterance so far"; finals are never batched. Grid: max partial batch B in 1/2/4/8 x
bucketing none / length buckets with upper bounds 2, 4, 8, 12, 15 s ((0,2], (2,4], (4,8], (8,12], (12,15], >15; only
partials of one bucket share a batch). Extra wait 0/10/20/40 ms depends on arrivals and cannot be measured offline: the
load test covers it. Batches here are always full (B members); a real batcher will often run smaller ones.

Lengths are drawn (seeded, with replacement) from the partial audio_s of the fresh n6 and n9 load-test runs. Each
member is cut from a load-test clip (lz / l7 / yeai sources, 3 pieces of 180 s, scripts/load_test.make_clips) starting
at an utterance onset (a recorded session final, so the cut is speech), preferring utterances at least that long and
never crossing a clip boundary. none: K batches with members drawn from the whole pool. bucket: K batches per bucket
with all members from that bucket; the config row weighs the buckets by their share of the pool (per bucket rows too).
Rounds are the outer loop (every config gets batch r before any gets batch r+1) so drift spreads over all configs; the
round loop stops early once --budget-min of GPU time has gone (stated in bench.json).

Per batch: pre (features for the list + to(device)), cuda-synchronised generate, post (decode), padding ratio
1 - sum(len) / (B x max len); per member the single-item decode of the same audio (text, times; singles run after the
batch in even rounds and before it in odd ones): exact match and CER
of batched vs single text (sub_cer.score_text normalisation, single as reference), empty outputs. Peak allocated is
taken around every batch; peak reserved and MemAvailable (before / min during / after) come from a memory pass at the
end that re-runs each config's largest batch after empty_cache. Devices of every parameter and of every input are
recorded; a batch whose inputs or model were not on CUDA is flagged and left out of the summaries.
Writes OUT_DIR/config.json, bench.json, bench.md; refuses an OUT_DIR that already has any of them.
"""
import argparse
import glob
import json
import os
import random
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SR = 16000
BOUNDS = (2, 4, 8, 12, 15)
BATCH_SIZES = (1, 2, 4, 8)
CLIP_S, PIECES = 180, 3                     # scripts/load_test.make_clips: 3 consecutive 180 s pieces per source
CFG = os.path.join(ROOT, "results", "missing_analysis", "config.json")
RUNS = os.path.join(ROOT, "results", "phase3", "load_2026-12-13", "runs")
POOL_GLOBS = ("fresh_n6_r*.json", "fresh_n9_r*.json")
OUTPUTS = ("config.json", "bench.json", "bench.md")


# ---------------------------------------------------------------- pure helpers (no torch)

def bucket_of(audio_s, bounds=BOUNDS) -> int:
    """Index of the bucket (lower, upper] holding audio_s; len(bounds) for anything above the last bound."""
    for i, ub in enumerate(bounds):
        if audio_s <= ub:
            return i
    return len(bounds)


def bucket_label(i, bounds=BOUNDS) -> str:
    return f">{bounds[-1]}" if i >= len(bounds) else f"({bounds[i - 1] if i else 0},{bounds[i]}]"


def padding_ratio(lengths) -> float:
    return 1.0 - sum(lengths) / (len(lengths) * max(lengths))


def draw_lengths(pool, n, rng, bucket=None, bounds=BOUNDS) -> list:
    """n lengths drawn with replacement from pool (only from one bucket when given)."""
    cand = pool if bucket is None else [x for x in pool if bucket_of(x, bounds) == bucket]
    if not cand:
        raise ValueError(f"no lengths in bucket {bucket_label(bucket, bounds)}")
    return [rng.choice(cand) for _ in range(n)]


def partial_lengths(paths) -> list:
    out = []
    for p in paths:
        with open(p) as f:
            out += [c["audio_s"] for c in json.load(f)["calls"] if c.get("kind") == "partial" and c.get("audio_s")]
    return out


def pick_segments(lengths, onsets, rng) -> list:
    """Per length (samples) one onset {src, start, dur, limit}: the cut [start, start+len) must end by limit (clip
    end); onsets whose utterance is at least that long are preferred; one onset is not used twice in a batch."""
    out, used = [], set()
    for n in lengths:
        fits = [o for o in onsets if o["start"] + n <= o["limit"]]
        for cand in ([o for o in fits if o["dur"] >= n and (o["src"], o["start"]) not in used],
                     [o for o in fits if (o["src"], o["start"]) not in used], fits):
            if cand:
                break
        if not cand:
            raise ValueError(f"no onset fits {n / SR:.2f} s")
        o = rng.choice(cand)
        used.add((o["src"], o["start"]))
        out.append(o)
    return out


def wpct(values, weights, q):
    """Weighted nearest-rank percentile: the smallest value whose cumulative weight share reaches q %."""
    pairs = sorted(zip(values, weights))
    total, acc = sum(w for _, w in pairs), 0.0
    for v, w in pairs:
        acc += w
        if acc >= total * q / 100.0 - 1e-12:
            return v
    return pairs[-1][0] if pairs else None


def existing_outputs(out_dir) -> list:
    return [f for f in OUTPUTS if os.path.exists(os.path.join(out_dir, f))]


def summarize(batches) -> dict:
    """Weighted (batch["weight"]) summary of batch records; flagged CPU batches are left out."""
    bs = [b for b in batches if not b["cpu_fallback"]]
    if not bs:
        return {"n_batches": 0, "cpu_fallback_excluded": len(batches)}
    w = [b["weight"] for b in bs]
    W = sum(w)
    wm = lambda xs: sum(x * k for x, k in zip(xs, w)) / W                                  # noqa: E731
    r2 = lambda x: round(x, 2)                                                              # noqa: E731
    gen = [b["gen_ms"] for b in bs]
    pad = [b["padding"] for b in bs]
    B = [len(b["members"]) for b in bs]
    am = wm([g / n for g, n in zip(gen, B)])
    sg = wm([sum(m["single_gen_ms"] for m in b["members"]) / len(b["members"]) for b in bs])
    am_tot = wm([(b["pre_ms"] + b["gen_ms"] + b["post_ms"]) / len(b["members"]) for b in bs])
    sg_tot = wm([sum(m["single_pre_ms"] + m["single_gen_ms"] + m["single_post_ms"] for m in b["members"])
                 / len(b["members"]) for b in bs])
    exact = wm([sum(m["exact"] for m in b["members"]) for b in bs]) / wm(B)
    err, ref = wm([sum(m["errors"] for m in b["members"]) for b in bs]), wm([sum(m["ref_chars"] for m in b["members"])
                                                                             for b in bs])
    return {"n_batches": len(bs), "n_items": sum(B), "cpu_fallback_excluded": len(batches) - len(bs),
            "batch_gen_ms": {"mean": r2(wm(gen)), "p50": r2(wpct(gen, w, 50)), "p95": r2(wpct(gen, w, 95)),
                             "max": r2(max(gen))},
            "batch_pre_ms_mean": r2(wm([b["pre_ms"] for b in bs])), "batch_post_ms_mean": r2(wm([b["post_ms"]
                                                                                                for b in bs])),
            "amortised_gen_ms_per_item": r2(am), "single_gen_ms_per_item": r2(sg), "speedup_gen": r2(sg / am),
            "amortised_total_ms_per_item": r2(am_tot), "single_total_ms_per_item": r2(sg_tot),
            "speedup_total": r2(sg_tot / am_tot),
            "padding": {"mean": round(wm(pad), 3), "p95": round(wpct(pad, w, 95), 3)},
            "exact_match_pct": round(100 * exact, 1), "cer_batch_vs_single_pct": round(100 * err / max(ref, 1e-9), 2),
            "empty_single": sum(m["empty_single"] for b in bs for m in b["members"]),
            "empty_batch": sum(m["empty_batch"] for b in bs for m in b["members"]),
            "peak_alloc_gb": r2(max(b["peak_alloc_gb"] for b in bs)),
            "input_devices": sorted({b["input_device"] for b in bs})}


# ---------------------------------------------------------------- machine state

def mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / 2**20, 2)
    return None


class MemMin(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.min, self.stop_ev = mem_available_gb(), threading.Event()

    def run(self):
        while not self.stop_ev.wait(0.01):
            self.min = min(self.min, mem_available_gb())


def gpu_util_samples(n=6, gap=0.5) -> list:
    out = []
    for _ in range(n):
        try:
            u = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
            out.append(float(u))
        except (subprocess.SubprocessError, ValueError, IndexError):
            out.append(None)
        time.sleep(gap)
    return out


def _sh(*cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------- plan

def load_onsets(cfgs, wav) -> list:
    from scripts.missing_analysis import session_finals
    out = []
    for c in cfgs:
        n = len(wav[c["name"]])
        for f in session_finals(c["session"]):
            s = f["start_ms"] * SR // 1000
            piece = s // (CLIP_S * SR)
            if piece < PIECES:
                out.append({"src": c["name"], "start": s, "dur": (f["end_ms"] - f["start_ms"]) * SR // 1000,
                            "limit": min(n, (piece + 1) * CLIP_S * SR)})
    return out


def make_units(pool, batches, seed, onsets) -> tuple:
    shares = {b: sum(bucket_of(x) == b for x in pool) / len(pool) for b in range(len(BOUNDS) + 1)}
    units = []
    for B in BATCH_SIZES:
        for mode, b in [("none", None)] + [("bucket", b) for b in range(len(BOUNDS) + 1) if shares[b] > 0]:
            rng = random.Random(f"{seed}:{B}:{mode}:{b}")
            plan = []
            for _ in range(batches):
                lens = draw_lengths(pool, B, rng, b)
                segs = pick_segments([int(round(x * SR)) for x in lens], onsets, rng)
                plan.append([{"len_s": x, "src": o["src"], "start": o["start"]} for x, o in zip(lens, segs)])
            units.append({"key": f"B{B}/{mode}" + (f"/{bucket_label(b)}" if b is not None else ""), "B": B,
                          "mode": mode, "bucket": None if b is None else bucket_label(b),
                          "weight": (shares[b] if b is not None else 1.0) / batches, "plan": plan})
    return units, {bucket_label(b): round(s, 4) for b, s in shares.items()}


# ---------------------------------------------------------------- GPU

def decode(p, audios):
    import torch
    t = time.perf_counter()
    inp, idx = p.inputs(audios)
    torch.cuda.synchronize()
    pre = time.perf_counter() - t
    dev = {str(inp[k].device) for k in ("input_features", "decoder_input_ids") if k in inp}
    seqs, gen = p.gen(inp)
    t = time.perf_counter()
    texts = p.texts(seqs, idx)
    post = time.perf_counter() - t
    return texts, {"pre_ms": round(1000 * pre, 2), "gen_ms": round(1000 * gen, 2), "post_ms": round(1000 * post, 2),
                   "rows": int(inp["input_features"].shape[0]), "input_device": ",".join(sorted(dev)),
                   "output_device": str(seqs.device)}


def run_batch(p, unit, items, wav, rnd, param_cuda):
    import torch
    from scripts.sub_cer import score_text
    audios = [wav[m["src"]][m["start"]:m["start"] + int(round(m["len_s"] * SR))] for m in items]
    singles_first = rnd % 2 == 1                    # alternate so neither side always runs on a just-warmed shape
    singles = [decode(p, [au]) for au in audios] if singles_first else None
    torch.cuda.reset_peak_memory_stats()
    bt, info = decode(p, audios)
    peak = torch.cuda.max_memory_allocated() / 2**30
    singles = singles or [decode(p, [au]) for au in audios]
    members = []
    for m, btxt, (st, s) in zip(items, bt, singles):
        sc = score_text(st[0], btxt)
        mem = {"len_s": m["len_s"], "src": m["src"], "start_ms": m["start"] * 1000 // SR,
               "single_pre_ms": s["pre_ms"], "single_gen_ms": s["gen_ms"], "single_post_ms": s["post_ms"],
               "exact": int(st[0] == btxt), "errors": sc["errors"], "ref_chars": sc["ref_chars"],
               "empty_single": int(not st[0]), "empty_batch": int(not btxt)}
        if st[0] != btxt:
            mem["text_single"], mem["text_batch"] = st[0], btxt
        members.append(mem)
    on_gpu = param_cuda and all(d.startswith("cuda") for d in info["input_device"].split(","))
    return {"unit": unit["key"], "round": rnd, "order": "singles_first" if singles_first else "batch_first",
            "t": round(time.time(), 2), "weight": unit["weight"],
            "lengths_s": [m["len_s"] for m in items], "padding": round(padding_ratio([len(a) for a in audios]), 4),
            **info, "chunked": info["rows"] != len(audios), "peak_alloc_gb": round(peak, 3),
            "cpu_fallback": not on_gpu, "members": members}


def memory_pass(p, unit, wav) -> dict:
    """Largest batch of the unit (B x max length) again after empty_cache: peak allocated / reserved, MemAvailable."""
    import torch
    items = max(unit["plan"], key=lambda b: len(b) * max(m["len_s"] for m in b))
    audios = [wav[m["src"]][m["start"]:m["start"] + int(round(m["len_s"] * SR))] for m in items]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = mem_available_gb()
    mm = MemMin()
    mm.start()
    _, info = decode(p, audios)
    mm.stop_ev.set()
    mm.join()
    return {"lengths_s": [m["len_s"] for m in items], "gen_ms": info["gen_ms"],
            "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "mem_available_gb": {"before": before, "min": mm.min, "after": mem_available_gb()}}


# ---------------------------------------------------------------- report

def md(r) -> str:
    c = r["config"]
    L = ["# 부분 결과 동적 배치 마이크로 벤치 (phase 3 task 3)", "",
         f"Cohere Transcribe 2.0 rev {c['model_revision']}, transformers {c['transformers']}, torch {c['torch']}, "
         f"seed {c['seed']}, 설정당 {c['batches']} 배치 (bucket 은 구간당), 실행된 라운드 {r['rounds_done']}/{c['batches']}",
         f"장치: 파라미터 {r['devices']['param_devices']}, 입력 {r['devices']['input_devices']}, "
         f"CPU 대체 배치 {r['devices']['cpu_fallback_batches']} (요약에서 제외)",
         f"GPU 벽시계 {r['gpu_wall_s']} s (모델 로드 {r['load_s']} s 포함), 그중 측정 라운드 {r['rounds_wall_s']} s, "
         f"모델 호출 합 {r['gpu_sum_s']} s; "
         f"GPU 사용률 시작 전 {r['gpu_util_before']} / 끝난 뒤 {r['gpu_util_after']} %",
         f"MemAvailable: 시작 {r['mem_available_gb']['start']} GB, 모델 로드 후 {r['mem_available_gb']['after_load']} GB, "
         f"끝 {r['mem_available_gb']['end']} GB; 모델 가중치 allocated {r['model_alloc_gb']} GB",
         f"길이 풀: {r['pool']['n']}개 부분 결과 ({', '.join(r['pool']['files'])}), 구간 비율 {r['pool']['bucket_share']}; "
         f"부하 중 단건 부분 gen p50/p95 {r['pool']['gen_ms_under_load']['p50']}/{r['pool']['gen_ms_under_load']['p95']} ms",
         "", "추가 대기 0/10/20/40 ms 는 도착 간격에 달려 있어 오프라인으로 잴 수 없음: 부하 시험에서 본다. "
         "여기 배치는 늘 B개로 꽉 찬다. bucket 행은 풀의 구간 비율로 가중한 값.", "",
         "## 설정별 요약", "",
         "| 설정 | 배치 | 배치 gen p50/p95 ms | p95 / B1 p95 | 분할 ms/건 | 단건 ms/건 | 속도 향상 gen (전체) | 전/후처리 ms | "
         "패딩 평균/p95 | 완전 일치 % | CER % | 빈 출력 단건/배치 | peak alloc / reserved GB | MemAvailable 전/최소/후 GB |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in r["configs"].items():
        if not s.get("n_batches"):
            L.append(f"| {k} | 0 | - | - | - | - | - | - | - | - | - | - | - | - |")
            continue
        m = s["memory"]
        b1 = r["configs"].get("B1/" + k.split("/")[1], {}).get("batch_gen_ms", {}).get("p95")
        L.append(f"| {k} | {s['n_batches']} | {s['batch_gen_ms']['p50']}/{s['batch_gen_ms']['p95']} | "
                 f"{round(s['batch_gen_ms']['p95'] / b1, 2) if b1 else '-'} | "
                 f"{s['amortised_gen_ms_per_item']} | {s['single_gen_ms_per_item']} | {s['speedup_gen']} "
                 f"({s['speedup_total']}) | {s['batch_pre_ms_mean']}/{s['batch_post_ms_mean']} | "
                 f"{s['padding']['mean']}/{s['padding']['p95']} | {s['exact_match_pct']} | "
                 f"{s['cer_batch_vs_single_pct']} | {s['empty_single']}/{s['empty_batch']} | "
                 f"{s['peak_alloc_gb']} / {m['peak_reserved_gb']} | {m['mem_available_gb']['before']}/"
                 f"{m['mem_available_gb']['min']}/{m['mem_available_gb']['after']} |")
    L += ["", "## 구간별 (bucket 설정, 가중 없음)", "",
          "| 설정 | 구간 | 배치 | 배치 gen p50/p95/max ms | 분할 ms/건 | 단건 ms/건 | 속도 향상 gen | 패딩 평균/p95 | 완전 일치 % | "
          "CER % | peak alloc GB |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in r["units"].items():
        if "/bucket/" not in k or not s.get("n_batches"):
            continue
        g = s["batch_gen_ms"]
        cfg, b = k.rsplit("/", 1)
        L.append(f"| {cfg} | {b} | {s['n_batches']} | {g['p50']}/{g['p95']}/{g['max']} | "
                 f"{s['amortised_gen_ms_per_item']} | {s['single_gen_ms_per_item']} | {s['speedup_gen']} | "
                 f"{s['padding']['mean']}/{s['padding']['p95']} | {s['exact_match_pct']} | "
                 f"{s['cer_batch_vs_single_pct']} | {s['peak_alloc_gb']} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--batches", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-min", type=float, default=15.0, help="stop starting new rounds after this much GPU time")
    ap.add_argument("--cfg", default=CFG)
    ap.add_argument("--runs", default=RUNS)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if existing_outputs(out):
        raise SystemExit(f"{out} already has {existing_outputs(out)}; refusing to overwrite")
    os.makedirs(out, exist_ok=True)

    import numpy as np
    import soundfile as sf
    import torch
    import transformers
    from scripts.cohere_probe import Probe, model_revision

    files = sorted(p for g in POOL_GLOBS for p in glob.glob(os.path.join(a.runs, g)))
    pool = partial_lengths(files)
    under_load = []
    for p in files:
        with open(p) as f:
            under_load += [c["gen_ms"] for c in json.load(f)["calls"] if c.get("kind") == "partial" and "gen_ms" in c]
    with open(a.cfg) as f:
        cfgs = json.load(f)
    wav = {}
    for c in cfgs:
        x, sr = sf.read(os.path.join(ROOT, c["wav"]), dtype="float32")
        assert sr == SR
        wav[c["name"]] = x if x.ndim == 1 else x.mean(1)
    onsets = load_onsets(cfgs, wav)
    units, shares = make_units(pool, a.batches, a.seed, onsets)

    config = {"argv": sys.argv, "args": vars(a), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "commit": _sh("git", "rev-parse", "HEAD"),
              "dirty": bool(_sh("git", "status", "--porcelain", "--", "scripts/batch_bench.py",
                                "scripts/cohere_probe.py", "scripts/sub_cer.py", "scripts/missing_analysis.py")),
              "model": "cohere-transcribe-2.0", "model_revision": model_revision(),
              "transformers": transformers.__version__, "torch": torch.__version__, "seed": a.seed,
              "batches": a.batches, "batch_sizes": BATCH_SIZES, "bucket_bounds_s": BOUNDS,
              "pool_files": [os.path.relpath(p, ROOT) for p in files], "onsets": len(onsets),
              "extra_wait_ms": "0/10/20/40 not measurable offline (depends on arrivals); covered by the load test"}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, ensure_ascii=False, indent=1)

    r = {"config": config, "gpu_util_before": gpu_util_samples(),
         "mem_available_gb": {"start": mem_available_gb()}}
    t_gpu = time.perf_counter()
    p = Probe()
    r["load_s"] = round(time.perf_counter() - t_gpu, 1)
    r["mem_available_gb"]["after_load"] = mem_available_gb()
    r["model_alloc_gb"] = round(torch.cuda.memory_allocated() / 2**30, 3)
    pdev = sorted({str(x.device) for x in p.model.parameters()} | {str(x.device) for x in p.model.buffers()})
    param_cuda = all(d.startswith("cuda") for d in pdev)
    r["devices"] = {"param_devices": pdev, "hf_device_map": getattr(p.model, "hf_device_map", None),
                    "cuda_device": torch.cuda.get_device_name(0)}
    print(f"model on {pdev} in {r['load_s']} s; {len(units)} units x {a.batches} rounds", flush=True)

    warm = random.Random(f"{a.seed}:warm")                       # untimed: first kernels / allocator growth
    for B in BATCH_SIZES:
        segs = pick_segments([int(round(x * SR)) for x in draw_lengths(pool, B, warm)], onsets, warm)
        decode(p, [wav[o["src"]][o["start"]:o["start"] + 5 * SR] for o in segs])

    batches, t0, rounds_done = [], time.perf_counter(), 0
    budget = a.budget_min * 60
    for rnd in range(a.batches):
        ts = time.perf_counter()
        for u in units:
            batches.append(run_batch(p, u, u["plan"][rnd], wav, rnd, param_cuda))
        rounds_done += 1
        el = time.perf_counter() - t0
        print(f"round {rnd + 1}/{a.batches}: {time.perf_counter() - ts:.1f} s (total {el:.0f} s)", flush=True)
        if el + el / rounds_done > budget and rnd + 1 < a.batches:
            print(f"budget {a.budget_min} min reached: stopping after {rounds_done} rounds", flush=True)
            break
    r["rounds_wall_s"] = round(time.perf_counter() - t0, 1)
    r["rounds_done"] = rounds_done
    mem = {u["key"]: memory_pass(p, u, wav) for u in units}
    r["gpu_wall_s"] = round(time.perf_counter() - t_gpu, 1)
    single_ms = [m["single_pre_ms"] + m["single_gen_ms"] + m["single_post_ms"] for b in batches for m in b["members"]]
    r["gpu_sum_s"] = round((sum(b["pre_ms"] + b["gen_ms"] + b["post_ms"] for b in batches) + sum(single_ms)) / 1000, 1)
    r["mem_available_gb"]["end"] = mem_available_gb()
    del p
    torch.cuda.empty_cache()
    r["gpu_util_after"] = gpu_util_samples()

    r["devices"]["input_devices"] = sorted({b["input_device"] for b in batches})
    r["devices"]["output_devices"] = sorted({b["output_device"] for b in batches})
    r["devices"]["cpu_fallback_batches"] = sum(b["cpu_fallback"] for b in batches)
    r["chunked_batches"] = sum(b["chunked"] for b in batches)
    ul = np.array(under_load)
    r["pool"] = {"n": len(pool), "files": [os.path.basename(p) for p in files], "bucket_share": shares,
                 "audio_s_pct": {q: round(float(np.percentile(pool, q)), 2) for q in (10, 50, 90, 95, 99)},
                 "gen_ms_under_load": {"p50": round(float(np.percentile(ul, 50)), 1),
                                       "p95": round(float(np.percentile(ul, 95)), 1), "n": len(ul)}}
    by_unit = {u["key"]: [b for b in batches if b["unit"] == u["key"]] for u in units}
    r["units"] = {k: {**summarize(v), "memory": mem[k]} for k, v in by_unit.items()}
    r["configs"] = {}
    for B in BATCH_SIZES:
        for mode in ("none", "bucket"):
            keys = [u["key"] for u in units if u["B"] == B and u["mode"] == mode]
            s = summarize([b for k in keys for b in by_unit[k]])
            worst = max((mem[k] for k in keys), key=lambda m: m["peak_reserved_gb"])
            r["configs"][f"B{B}/{mode}"] = {**s, "memory": {**worst, "mem_available_gb": {
                "before": max(mem[k]["mem_available_gb"]["before"] for k in keys),
                "min": min(mem[k]["mem_available_gb"]["min"] for k in keys),
                "after": min(mem[k]["mem_available_gb"]["after"] for k in keys)}}}
    r["batches"] = batches
    with open(os.path.join(out, "bench.json"), "w") as f:
        json.dump(r, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "bench.md"), "w") as f:
        f.write(md(r))
    print(md(r))


if __name__ == "__main__":
    main()
