"""Scheduler conditions side by side, beyond sched_load's summary: tail latency (p99, max), partial-display stalls,
per-stream spread (does one meeting starve?) and the anatomy of a final's wait (the partial still on the GPU when it
asked vs. the finals queued ahead).

  envs/gateway/bin/python scripts/sched_compare.py RUN_DIR OUT_DIR [--conds base,prio,fresh,adapt]

RUN_DIR is a scripts/sched_load.py run (runs/<sched>_n<streams>_r<rep>.json). Reads only; writes OUT_DIR/compare.json
and OUT_DIR/compare.md. Every stream of a run is one 180 s clip = one meeting's worth of audio."""
import argparse
import glob
import json
import math
import os
import re
import statistics

STALL_MS = 3000          # a partial (live caption) not updated for this long is a visible stall
RUN_RE = re.compile(r"(?P<sched>[a-z]+(?:@[a-z0-9]+)?)_n(?P<n>\d+)_r(?P<rep>\d+)\.json$")
GPU_KINDS = ("partial", "final", "offline")


def pctl(xs, p):
    """Nearest-rank percentile (p in 0..100); None for an empty list."""
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[max(0, math.ceil(p / 100 * len(xs)) - 1)]


def lock_spans(calls) -> list:
    """Each GPU call as {kind, req, grant, release, run_ms, ...} in unix s: the call record's t is taken after post-
    processing, which runs after the lock is released."""
    out = []
    for c in calls:
        if c.get("kind") not in GPU_KINDS or c.get("cancelled") or c.get("rider") or not c.get("run_ms"):
            continue                 # a rider (partial batching) rode on its leader's call: not a lock span
        # a batch leader that gave the gate to finals (yield_ms) held it only for the rest of its run
        y = c.get("yield_ms") or 0.0
        release = c["t"] - (c.get("post_ms") or 0.0) / 1000
        grant = release - (c["run_ms"] - y) / 1000
        out.append({**c, "run_ms": c["run_ms"] - y, "req": grant - ((c.get("wait_ms") or 0.0) + y) / 1000,
                    "grant": grant, "release": release})
    return sorted(out, key=lambda s: s["grant"])


def wait_breakdown(calls) -> list:
    """Per final: its wait split into the call already holding the lock when it asked (running_partial_ms /
    running_final_ms: the rest of that call) and the calls granted between its request and its grant (finals_ahead_ms,
    partials_ahead_ms: their run time)."""
    spans = lock_spans(calls)
    out = []
    for f in spans:
        if f["kind"] != "final":
            continue
        row = {"wait_ms": f.get("wait_ms") or 0.0, "running_partial_ms": 0.0, "running_final_ms": 0.0,
               "finals_ahead_ms": 0.0, "partials_ahead_ms": 0.0, "n_finals_ahead": 0, "running_partial_run_ms": None}
        for s in spans:
            if s is f:
                continue
            if s["grant"] < f["req"] < s["release"]:
                rest = 1000 * (s["release"] - f["req"])
                if s["kind"] == "partial":
                    row["running_partial_ms"] += rest
                    row["running_partial_run_ms"] = s["run_ms"]
                else:
                    row["running_final_ms"] += rest
            elif f["req"] <= s["grant"] < f["grant"]:
                if s["kind"] == "partial":
                    row["partials_ahead_ms"] += s["run_ms"]
                else:
                    row["finals_ahead_ms"] += s["run_ms"]
                    row["n_finals_ahead"] += 1
        out.append(row)
    return out


def stream_row(c: dict) -> dict:
    """One stream (one meeting): its tails and its live-caption stalls."""
    e2f, vad = c.get("end_to_final_list") or [], c.get("speech_end_to_final_list") or []
    gaps, first = c.get("partial_gap_list") or [], c.get("partial_first_list") or []
    r = {"clip": c.get("clip"), "n_finals": len(e2f)}
    for name, xs in (("e2f", e2f), ("vad_e2f", vad)):
        for p in (50, 95, 99):
            r[f"{name}_p{p}"] = pctl(xs, p)
        r[f"{name}_max"] = max(xs) if xs else None
    r.update(gap_p50=pctl(gaps, 50), gap_p95=pctl(gaps, 95), gap_max=max(gaps) if gaps else None,
             stalls_3s=sum(1 for g in gaps if g >= STALL_MS), first_3s=sum(1 for g in first if g >= STALL_MS),
             first_p95=pctl(first, 95), first_max=max(first) if first else None,
             partials_per_min=(c.get("n_partials") or 0) / c["audio_s"] * 60 if c.get("audio_s") else None)
    return r


def _q(xs):
    return {"p50": pctl(xs, 50), "p95": pctl(xs, 95), "p99": pctl(xs, 99), "max": max(xs) if xs else None,
            "n": len(xs)}


def run_stats(run: dict) -> dict:
    wall = run["t1"] - run["t0"]
    gpu = [c for c in run["calls"] if c.get("kind") in GPU_KINDS]
    got = [c for c in gpu if not c.get("cancelled")]             # results, riders included
    done = [c for c in got if not c.get("rider")]                # GPU calls
    rows = [stream_row(c) for c in run["clients"]]
    p95s = [r["e2f_p95"] for r in rows if r["e2f_p95"] is not None]
    rates = [r["partials_per_min"] for r in rows if r["partials_per_min"] is not None]
    return {"rows": rows,
            "lock_occupancy": sum(c["run_ms"] - (c.get("yield_ms") or 0.0) for c in done) / 1000 / wall,
            "partial_calls_per_s": sum(1 for c in got if c["kind"] == "partial") / wall,
            "gpu_partial_calls_per_s": sum(1 for c in done if c["kind"] == "partial") / wall,
            "decoded_audio_s_per_s": sum(c.get("audio_s") or 0 for c in got) / wall,
            "finals_per_min": sum(1 for c in done if c["kind"] == "final") / wall * 60,
            "cancelled_partials": sum(1 for c in gpu if c.get("cancelled")),
            # spread between the streams of this run: the slowest meeting against the typical one
            "e2f_p95_worst_over_median": (max(p95s) / statistics.median(p95s)) if len(p95s) > 1 and
            statistics.median(p95s) > 0 else None,
            "partial_rate_min_over_median": (min(rates) / statistics.median(rates)) if len(rates) > 1 and
            statistics.median(rates) > 0 else None,
            "breakdown": wait_breakdown(run["calls"]),
            "partials": [c for c in done if c["kind"] == "partial"]}


def batch_stats(runs: list) -> dict:
    """Partial batching (task 3): members per GPU partial call, share of partial results that came from a batched
    call, padding, GPU time (sum of generate) per minute, CPU feature time (outside / inside the lock), text time."""
    calls = [c for r in runs for c in r["calls"] if c.get("kind") in GPU_KINDS and not c.get("cancelled")]
    gp = [c for c in calls if c["kind"] == "partial" and not c.get("rider")]
    riders = [c for c in calls if c["kind"] == "partial" and c.get("rider")]
    leaders = [c for c in gp if (c.get("batch") or 1) > 1]
    wall = sum(r["t1"] - r["t0"] for r in runs)
    n_res = len(gp) + len(riders)
    return {"mean_batch": statistics.mean([c.get("batch") or 1 for c in gp]) if gp else None,
            "batched_share": (len(riders) + len(leaders)) / n_res if n_res else None,
            "pad": _q([c["pad"] for c in leaders if c.get("pad") is not None]),
            "gpu_s_per_min": sum(c.get("gen_ms") or 0 for c in calls if not c.get("rider")) / 1000 / wall * 60
            if wall else None,
            "gen_ms_partial_call": _q([c["gen_ms"] for c in gp if c.get("gen_ms") is not None]),
            "pre_ms": _q([c["pre_ms"] for c in calls if c.get("pre_ms") is not None]),
            "pre_in_ms": _q([c["pre_in_ms"] for c in calls if c.get("pre_in_ms") is not None]),
            "post_ms": _q([(c.get("post_ms") or 0) + (c.get("post_in_ms") or 0) for c in calls if not c.get("rider")])}


def final_match(runs_a: list, runs_b: list) -> dict:
    """Finals of the same clip and repetition under two conditions, matched by start ms (stream_client's
    final_texts are [start_ms, text]): how many exist in both and how many of those have the same text (finals are
    never batched; differences come from timing). A final whose start moved counts as missing, not as different:
    compare utts_a / utts_b / common as well."""
    def texts(runs):
        return {(r["rep"], c["clip"]): {u: t for u, t in c.get("final_texts") or []} for r in runs for c in r["clients"]}
    a, b = texts(runs_a), texts(runs_b)
    common = same = na = nb = 0
    for k in set(a) & set(b):
        na, nb = na + len(a[k]), nb + len(b[k])
        both = set(a[k]) & set(b[k])
        common += len(both)
        same += sum(1 for u in both if a[k][u] == b[k][u])
    return {"utts_a": na, "utts_b": nb, "common": common, "same_text": same,
            "same_pct": round(100 * same / common, 2) if common else None}


def cond_stats(runs: list) -> dict:
    rs = [run_stats(r) for r in runs]
    clients = [c for r in runs for c in r["clients"]]
    rows = [row for r in rs for row in r["rows"]]
    cat = lambda k: [x for c in clients for x in (c.get(k) or [])]   # noqa: E731
    bd = [b for r in rs for b in r["breakdown"]]
    parts = [p for r in rs for p in r["partials"]]
    fin = [c for r in runs for c in r["calls"] if c.get("kind") == "final" and not c.get("cancelled")]
    audio_min = sum(c.get("audio_s") or 0 for c in clients) / 60
    worst = max(rows, key=lambda r: (r["e2f_max"] or 0)) if rows else None
    stalls = sum(r["stalls_3s"] for r in rows)
    mean = lambda k: statistics.mean(r[k] for r in rs) if rs else None   # noqa: E731
    vals = lambda k: [r[k] for r in rs if r[k] is not None]   # noqa: E731
    return {
        "runs": len(runs), "streams": len(rows),
        "e2f": _q(cat("end_to_final_list")), "vad_e2f": _q(cat("speech_end_to_final_list")),
        "gap": _q(cat("partial_gap_list")), "first": _q(cat("partial_first_list")),
        "stalls_3s": stalls, "stalls_3s_per_10min": stalls / audio_min * 10 if audio_min else None,
        "first_3s": sum(r["first_3s"] for r in rows),
        "streams_with_stall": sum(1 for r in rows if r["stalls_3s"]),
        "worst_stream": worst,
        "per_stream": {k: {"median": statistics.median([r[k] for r in rows if r[k] is not None]),
                           "max": max(r[k] for r in rows if r[k] is not None)}
                       for k in ("e2f_p99", "vad_e2f_p99", "gap_max", "stalls_3s") if any(r[k] is not None
                                                                                         for r in rows)},
        "spread": {"e2f_p95_worst_over_median": max(vals("e2f_p95_worst_over_median"), default=None),
                   "partial_rate_min_over_median": min(vals("partial_rate_min_over_median"), default=None)},
        "throughput": {"lock_occupancy": mean("lock_occupancy"), "partial_calls_per_s": mean("partial_calls_per_s"),
                       "gpu_partial_calls_per_s": mean("gpu_partial_calls_per_s"),
                       "decoded_audio_s_per_s": mean("decoded_audio_s_per_s"), "finals_per_min": mean("finals_per_min"),
                       "cancelled_partials": sum(r["cancelled_partials"] for r in rs)},
        # the final's request (session) -> GPU grant, and the part of it spent before entering the gate (prio: its
        # own connection's partial still queued / running)
        "final_req": _q([c["req_ms"] for c in fin if c.get("req_ms") is not None]),
        "outside_gate": _q([c["req_ms"] - (c.get("wait_ms") or 0.0) for c in fin if c.get("req_ms") is not None]),
        "wait": {k: _q([b[k] for b in bd]) for k in ("wait_ms", "running_partial_ms", "finals_ahead_ms",
                                                     "partials_ahead_ms")},
        # among the slowest 5 % of final waits: how much was the partial still running, how much finals ahead
        "wait_tail": _tail_share(bd),
        "batch": batch_stats(runs),
        "partial_run": {"run_ms": _q([p["run_ms"] for p in parts]), "gen_ms": _q([p.get("gen_ms") for p in parts
                                                                                  if p.get("gen_ms") is not None]),
                        "audio_s": _q([p.get("audio_s") for p in parts]),
                        "pre_in_ms": _q([p["pre_in_ms"] for p in parts if p.get("pre_in_ms") is not None]),
                        "with_pre_in": sum(1 for p in parts if p.get("pre_in_ms") is not None)},
    }


def _tail_share(bd):
    cut = pctl([b["wait_ms"] for b in bd], 95)
    tail = [b for b in bd if cut is not None and b["wait_ms"] >= cut]
    if not tail:
        return None
    tot = sum(b["wait_ms"] for b in tail) or 1.0
    return {"n": len(tail), "p95_cut_ms": cut,
            "running_partial_share": sum(b["running_partial_ms"] for b in tail) / tot,
            "finals_ahead_share": sum(b["finals_ahead_ms"] for b in tail) / tot,
            "partials_ahead_share": sum(b["partials_ahead_ms"] for b in tail) / tot,
            "running_partial_run_ms_p50": pctl([b["running_partial_run_ms"] for b in tail
                                                if b["running_partial_run_ms"] is not None], 50)}


def load(run_dir, conds) -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "runs", "*.json"))):
        m = RUN_RE.search(os.path.basename(p))
        if not m or m["sched"] not in conds:
            continue
        with open(p) as f:
            out.setdefault((m["sched"], int(m["n"])), []).append(json.load(f))
    return out


def _f(x, nd=0):
    if x is None:
        return "–"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def md(res: dict, conds) -> str:
    keys = sorted(res, key=lambda k: (k[1], conds.index(k[0])))
    q4 = lambda q: " / ".join(_f(q[k]) for k in ("p50", "p95", "p99", "max"))   # noqa: E731
    L = ["# 스케줄러 조건 상세 비교", "",
         "모든 수치는 ms. 한 스트림 = 180초 클립 1개 = 회의 1개 분량. 조건별 3회 실행을 모은 값(워밍업 제외).", "",
         "## 1. 확정 지연 꼬리", "",
         "| 조건 | 동시 | 끝 판정→확정 (VAD 대기 제외) p50/p95/p99/최대 | 말 끝→확정 (VAD 대기 포함) p50/p95/p99/최대 | 확정 수 |",
         "|---|---|---|---|---|"]
    for k in keys:
        s = res[k]
        L.append(f"| {k[0]} | {k[1]} | {q4(s['e2f'])} | {q4(s['vad_e2f'])} | {s['e2f']['n']} |")
    L += ["", "## 2. 임시 자막 갱신", "",
          "갱신 간격 = 같은 발화의 임시 자막 사이 간격. 3초 이상 = 화면 자막이 3초 넘게 멈춘 횟수(발화 중).", "",
          "| 조건 | 동시 | 갱신 간격 p50/p95/p99/최대 | 3초+ 멈춤 (총 / 10분당 / 멈춘 스트림 수) | 첫 표시 p95/최대 | 첫 표시 3초+ |",
          "|---|---|---|---|---|---|"]
    for k in keys:
        s = res[k]
        L.append(f"| {k[0]} | {k[1]} | {q4(s['gap'])} | {s['stalls_3s']} / {_f(s['stalls_3s_per_10min'], 1)} / "
                 f"{s['streams_with_stall']}of{s['streams']} | {_f(s['first']['p95'])} / {_f(s['first']['max'])} | "
                 f"{s['first_3s']} |")
    L += ["", "## 3. 한 회의의 최악 경험과 스트림 간 편차", "",
          "스트림별 값의 중앙값 / 최댓값. 편차 = 한 실행 안에서 가장 느린 스트림의 확정 p95 ÷ 스트림 중앙값(최댓값), "
          "임시 갱신 횟수 최솟값 ÷ 중앙값(최솟값; 1보다 많이 작으면 특정 회의가 굶은 것).", "",
          "| 조건 | 동시 | 스트림 확정 p99 중앙/최대 | 스트림 최대 갱신 공백 중앙/최대 | 스트림당 3초+ 멈춤 중앙/최대 | "
          "확정 p95 최악÷중앙 | 임시 횟수 최소÷중앙 | 최악 스트림 (확정 최대 / 공백 최대) |",
          "|---|---|---|---|---|---|---|---|"]
    for k in keys:
        s = res[k]
        ps, w = s["per_stream"], s["worst_stream"] or {}
        g = lambda name: f"{_f(ps[name]['median'])} / {_f(ps[name]['max'])}" if name in ps else "–"   # noqa: E731
        L.append(f"| {k[0]} | {k[1]} | {g('e2f_p99')} | {g('gap_max')} | {g('stalls_3s')} | "
                 f"{_f(s['spread']['e2f_p95_worst_over_median'], 2)} | "
                 f"{_f(s['spread']['partial_rate_min_over_median'], 2)} | "
                 f"{w.get('clip')} ({_f(w.get('e2f_max'))} / {_f(w.get('gap_max'))}) |")
    L += ["", "## 4. 확정 대기의 구성", "",
          "확정 요청→GPU = 세션이 확정을 요청한 때부터 GPU를 잡을 때까지(사용자가 실제로 기다리는 부분). GPU 대기열 밖 = "
          "그중 게이트에 들어가기 전 시간(같은 연결의 임시 호출이 끝나길 기다림 + 특징 계산). GPU 대기 = 게이트 안 대기: "
          "확정 요청 시 GPU를 잡고 있던 임시 호출의 남은 시간(진행 중 임시) + 요청 뒤 먼저 실행된 호출(앞선 확정·임시). "
          "꼬리 = 대기 상위 5 %에서 각 성분이 차지한 비율.", "",
          "| 조건 | 동시 | 확정 요청→GPU p50/p95/p99 | 그중 GPU 대기열 밖 p50/p95 | GPU 대기 p50/p95/p99 | 진행 중 임시 몫 p50/p95 | 앞선 확정 몫 p50/p95 | 앞선 임시 몫 p95 | "
          "꼬리 비율 (진행 중 임시 / 앞선 확정 / 앞선 임시) | 임시 1회 GPU 점유 p50/p95 | 임시 오디오 길이 p50/p95 (s) | "
          "락 안 특징 재계산 p50/p95 (횟수) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        s = res[k]
        w, t, pr = s["wait"], s["wait_tail"] or {}, s["partial_run"]
        fr, og = s["final_req"], s["outside_gate"]
        tail = (f"{_f(t.get('running_partial_share', 0) * 100)}% / {_f(t.get('finals_ahead_share', 0) * 100)}% / "
                f"{_f(t.get('partials_ahead_share', 0) * 100)}%") if t else "–"
        L.append(f"| {k[0]} | {k[1]} | {_f(fr['p50'])} / {_f(fr['p95'])} / {_f(fr['p99'])} | "
                 f"{_f(og['p50'])} / {_f(og['p95'])} | {_f(w['wait_ms']['p50'])} / {_f(w['wait_ms']['p95'])} / "
                 f"{_f(w['wait_ms']['p99'])} | {_f(w['running_partial_ms']['p50'])} / "
                 f"{_f(w['running_partial_ms']['p95'])} | {_f(w['finals_ahead_ms']['p50'])} / "
                 f"{_f(w['finals_ahead_ms']['p95'])} | {_f(w['partials_ahead_ms']['p95'])} | {tail} | "
                 f"{_f(pr['run_ms']['p50'])} / {_f(pr['run_ms']['p95'])} | {_f(pr['audio_s']['p50'], 1)} / "
                 f"{_f(pr['audio_s']['p95'], 1)} | {_f(pr['pre_in_ms']['p50'])} / {_f(pr['pre_in_ms']['p95'])} "
                 f"({pr['with_pre_in']}) |")
    L += ["", "## 5. 처리량 (실행 평균)", "",
          "| 조건 | 동시 | GPU 락 점유율 | 임시 호출/s | 디코딩한 오디오 s/s | 확정/분 | 버린 임시 요청 (3회 합) |",
          "|---|---|---|---|---|---|---|"]
    for k in keys:
        t = res[k]["throughput"]
        L.append(f"| {k[0]} | {k[1]} | {_f(t['lock_occupancy'], 2)} | {_f(t['partial_calls_per_s'], 2)} | "
                 f"{_f(t['decoded_audio_s_per_s'], 2)} | {_f(t['finals_per_min'], 1)} | {t['cancelled_partials']} |")
    L += ["", "## 6. 임시 배치 (작업 3)", "",
          "평균 배치 = GPU 임시 호출 1회에 함께 디코딩한 수(단독 = 1). 배치 몫 = 임시 결과 중 배치 호출에서 나온 비율. "
          "패딩 = 1 − 실제 길이 합 ÷ (배치 크기 × 최대 길이). GPU 시간 = generate 합계(분당 s). CPU 앞 = 특징 계산 "
          "(락 밖 / 락 안), CPU 뒤 = 텍스트 변환. 확정 일치 = 기준 조건과 같은 클립·반복·발화 번호의 확정 문장이 "
          "글자까지 같은 비율(발화는 시작 ms로 맞춤; 뒤의 두 수 = 기준·이 조건의 확정 수).", "",
          "| 조건 | 동시 | 평균 배치 | 배치 몫 | 패딩 p50/p95 | GPU s/분 | 임시 호출 generate p50/p95 | CPU 앞 락 밖 p50/p95 | "
          "CPU 앞 락 안 p50/p95 | CPU 뒤 p50/p95 | GPU 임시 호출/s | 확정 일치 (같은 / 공통 발화) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        b, t, fm = res[k]["batch"], res[k]["throughput"], res[k].get("final_match")
        p2 = lambda q: f"{_f(q['p50'], 1)} / {_f(q['p95'], 1)}"   # noqa: E731
        L.append(f"| {k[0]} | {k[1]} | {_f(b['mean_batch'], 2)} | {_f(b['batched_share'], 2)} | "
                 f"{_f(b['pad']['p50'], 2)} / {_f(b['pad']['p95'], 2)} | {_f(b['gpu_s_per_min'], 1)} | "
                 f"{p2(b['gen_ms_partial_call'])} | {p2(b['pre_ms'])} | {p2(b['pre_in_ms'])} | {p2(b['post_ms'])} | "
                 f"{_f(t.get('gpu_partial_calls_per_s'), 2)} | "
                 + (f"{fm['same_pct']}% ({fm['same_text']} / {fm['common']} 공통, {fm['utts_a']}·{fm['utts_b']})"
                    if fm else ("기준" if k[0] == conds[0] else "–")) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--conds", default="base,prio,fresh,adapt")
    a = ap.parse_args()
    conds = a.conds.split(",")
    runs = load(a.run_dir, conds)
    res = {k: cond_stats(v) for k, v in runs.items()}
    for k in res:                     # finals against the first condition (the baseline) at the same stream count
        if k[0] != conds[0] and (conds[0], k[1]) in runs:
            res[k]["final_match"] = final_match(runs[(conds[0], k[1])], runs[k])
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "compare.json"), "w") as f:
        json.dump({f"{k[0]}_n{k[1]}": v for k, v in res.items()}, f, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(a.out_dir, "compare.md"), "w") as f:
        f.write(md(res, conds))
    print(os.path.join(a.out_dir, "compare.md"))


if __name__ == "__main__":
    main()
