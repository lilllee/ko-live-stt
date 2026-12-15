"""Phase-3 task 1: final-first scheduling conditions under concurrent meeting streams (cohere + diar, words split).

  envs/gateway/bin/python scripts/sched_load.py run OUT_DIR [--scheds base,prio,fresh,adapt] [--streams 1,3,6,9]
      (a condition may carry partial batching, task 3: fresh@b4w10k = STT_SCHED=fresh with STT_PBATCH
       max=4,wait=10,buckets=2/4/8/12/15; b<max>, optional w<wait ms>, optional k = length buckets)
                                                          [--reps 3] [--clip-s 180]
  envs/gateway/bin/python scripts/sched_load.py summary OUT_DIR [--cfg results/missing_analysis/config.json]

run: the 9 clips of scripts/load_test.py (lz / l7 / yeai x 3 pieces of --clip-s). Repetitions are the outer loop; in
each, every condition restarts the cohere worker with STT_SCHED=<condition> (engines/sched.py), streams a 30 s warm-up
clip that is not recorded, then 1/3/6/9 streams through the gateway (STT_SPEAKER_SPLIT=words) with load_test.one_run.
Per run OUT_DIR/runs/<sched>_n<N>_r<rep>.json (never overwritten: re-running resumes); OUT_DIR/config.json records the
command, commit, model revision and library versions. The worker is left on the default (STT_SCHED=fresh, no batching).

summary: per condition and stream count, raw per-utterance / per-call values pooled over repetitions, then
percentiles (stream_client.pct); per_rep keeps each run's own numbers. Queue times come from the worker's calls:
wait = gate / lock queue only; final req = from the `end` reaching the worker to the GPU (includes waiting for the
connection's own partial). Final latency: speech end -> final includes the gateway's VAD end-of-speech wait; gateway
end -> final does not. CER: each clip's finals against the subtitles of that piece (same normalisation as sub_cer).
Writes OUT_DIR/summary.json and OUT_DIR/summary.md.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

import httpx
import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.textnorm import normalize  # noqa: E402
from scripts import load_test  # noqa: E402
from scripts.stream_client import pct  # noqa: E402
from scripts.sub_cer import parse_subs, score_text  # noqa: E402
from engines.sched import DEFAULT_SCHED  # noqa: E402

SCHEDS = ("base", "prio", "fresh", "adapt")
CFG = os.path.join(ROOT, "results", "missing_analysis", "config.json")
COHERE = load_test.COHERE
MODEL_DIR = os.path.join(ROOT, "models", "cohere-transcribe-2.0")


def _sh(*cmd, env=None):
    return subprocess.run(list(cmd), cwd=ROOT, env=env, capture_output=True, text=True)


BUCKETS = "2/4/8/12/15"


def cond_env(cond):
    """Condition name -> (STT_SCHED, STT_PBATCH): "fresh@b4w10k" -> ("fresh", "max=4,wait=10,buckets=2/4/8/12/15")."""
    sched, at, b = cond.partition("@")
    if sched not in SCHEDS or (at and not b):
        raise SystemExit(f"unknown condition {cond!r}")
    if not b:
        return sched, ""
    m = re.fullmatch(r"b(\d+)(?:w(\d+))?(k)?", b)
    if not m or sched == "base":
        raise SystemExit(f"bad batching condition {cond!r} (b<max>[w<ms>][k], not with base)")
    spec = f"max={m[1]}" + (f",wait={m[2]}" if m[2] else "") + (f",buckets={BUCKETS}" if m[3] else "")
    return sched, spec


def restart_worker(cond):
    sched, batch = cond_env(cond)
    env = {**os.environ, "STT_SCHED": sched, "STT_PBATCH": batch}
    _sh(os.path.join(ROOT, "scripts", "svc.sh"), "stop", "cohere")
    r = _sh(os.path.join(ROOT, "scripts", "svc.sh"), "start", "cohere", env=env)
    if r.returncode != 0:
        raise SystemExit(f"cohere did not start with STT_SCHED={sched} STT_PBATCH={batch}: {r.stdout[-500:]}")
    info = httpx.get(f"{COHERE}/info", timeout=10).json()
    if info["params"].get("sched") != sched or (info["params"].get("pbatch") or "") != batch:
        raise SystemExit(f"cohere reports {info['params'].get('sched')!r} / {info['params'].get('pbatch')!r}, "
                         f"wanted {sched!r} / {batch!r}")
    return info


def warm_up(out_dir, clips):
    p = os.path.join(out_dir, "clips", "warm.wav")
    if not os.path.exists(p):
        a, sr = sf.read(clips[0], dtype="int16")
        sf.write(p, a[:30 * sr], sr, subtype="PCM_16")
    subprocess.run([load_test.PY, os.path.join(ROOT, "scripts", "stream_client.py"), p, "--model", "cohere", "--diar",
                    "--tail", "30"], cwd=ROOT, capture_output=True, text=True)


def manifest(a) -> dict:
    meta = {}
    for fn in sorted(os.listdir(os.path.join(MODEL_DIR, ".cache", "huggingface", "download"))):
        if fn.endswith(".metadata"):
            with open(os.path.join(MODEL_DIR, ".cache", "huggingface", "download", fn)) as f:
                meta = {"model_revision": f.readline().strip()}
            break
    libs = _sh(os.path.join(ROOT, "envs", "cohere", "bin", "python"), "-c",
               "import transformers, torch; print(transformers.__version__, torch.__version__)").stdout.split()
    return {"argv": sys.argv, "args": vars(a), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "commit": _sh("git", "rev-parse", "HEAD").stdout.strip(),
            "dirty": bool(_sh("git", "status", "--porcelain", "--untracked-files=no").stdout.strip()),
            "model": "cohere-transcribe-2.0", **meta, "transformers": libs[0] if libs else None,
            "torch": libs[1] if len(libs) > 1 else None, "speaker_split": "words", "seeds": "none (fixed input clips)",
            "conditions": {"base": "one threading.Lock (previous behaviour)", "prio": "finals before waiting partials",
                           "fresh": "prio + drop a waiting partial when its utterance ends + decode the newest audio",
                           "adapt": "fresh + partial interval 1.0 -> 1.5 -> 2.5 s under overload",
                           "<cond>@b<N>[w<ms>][k]": "partial batching (STT_PBATCH, engines/sched.py): up to N "
                           "partials per call, extra wait ms, k = same length bucket only (" + BUCKETS + " s)"}}


def run(a):
    clips = load_test.make_clips(a.out, a.clip_s)
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)
    cfg_path = os.path.join(a.out, "config.json")
    if not os.path.exists(cfg_path):
        with open(cfg_path, "w") as f:
            json.dump(manifest(a), f, ensure_ascii=False, indent=1)
    streams = [int(x) for x in a.streams.split(",")]
    load_test.restart_gateway("words")
    current = None
    try:
        for rep in range(1, a.reps + 1):
            for sched in a.scheds.split(","):
                todo = [n for n in streams
                        if not os.path.exists(os.path.join(a.out, "runs", f"{sched}_n{n}_r{rep}.json"))]
                if not todo:
                    continue
                info = restart_worker(sched)
                current = sched
                warm_up(a.out, clips)
                for n in todo:
                    path = os.path.join(a.out, "runs", f"{sched}_n{n}_r{rep}.json")
                    print(f"== {time.strftime('%H:%M:%S')} {sched} n={n} rep={rep}", flush=True)
                    load_test.one_run(path, sched, n, rep, clips, a.out)
                    with open(path) as f:
                        rec = json.load(f)
                    rec.update(sched=sched, split="words", worker_params=info["params"])
                    with open(path + ".tmp", "w") as f:
                        json.dump(rec, f, ensure_ascii=False)
                    os.replace(path + ".tmp", path)
    finally:
        if current != DEFAULT_SCHED:
            restart_worker(DEFAULT_SCHED)           # leave the default running (no batching)


# ---- summary

def clip_refs(cfg_path, clip_s) -> dict:
    """'lz_0.wav' -> the subtitles of that piece of the video (cues starting inside it)."""
    with open(cfg_path) as f:
        cfgs = json.load(f)
    out = {}
    for c in cfgs:
        with open(os.path.join(ROOT, c["vtt"]) if not os.path.isabs(c["vtt"]) else c["vtt"], encoding="utf-8-sig") as f:
            text = f.read()
        for k in range(3):
            a = c["from_s"] + k * clip_s
            out[f"{c['name']}_{k}.wav"] = " ".join(x["text"] for x in parse_subs(text, a, a + clip_s))
    return out


def _bigrams(s):
    return {s[i:i + 2] for i in range(len(s) - 1)}


def mixing_suspects(final_texts, own_ref, other_refs, min_chars=15) -> list:
    """Finals that look like another stream's speech: under 30 % of their character pairs occur in their own clip's
    subtitles while 60 % or more occur in one of other_refs (the clips streamed at the same time). Finals under
    min_chars characters are not judged (short greetings recur everywhere). A suspect is for review, not a proven
    mix-up: subtitles miss some speech."""
    own = _bigrams(normalize(own_ref).replace(" ", ""))
    others = [_bigrams(normalize(r).replace(" ", "")) for r in other_refs]
    out = []
    for t in final_texts:
        b = _bigrams(normalize(t).replace(" ", ""))
        if len(b) + 1 < min_chars:
            continue
        share = lambda ref: len(b & ref) / len(b)          # noqa: E731
        if share(own) < 0.3 and any(share(o) >= 0.6 for o in others):
            out.append(t)
    return out


def _q(xs, mx=False):
    d = {"p50": pct(xs, 0.5), "p95": pct(xs, 0.95), "n": len(xs)}
    if mx:
        d["max"] = round(max(xs), 1) if xs else None
    return d


def _cer(rows):
    e, r = sum(x["errors"] for x in rows), sum(x["ref_chars"] for x in rows)
    return {"cer": round(100.0 * e / max(r, 1), 2), "errors": e, "ref_chars": r}


def _cond_key(k):
    s = k[0].partition("@")[0]
    return (SCHEDS.index(s) if s in SCHEDS else len(SCHEDS), k[0], k[1])


def summary(out_dir, cfg_path=CFG, clip_s=180) -> dict:
    runs = []
    for fn in sorted(os.listdir(os.path.join(out_dir, "runs"))):
        if fn.endswith(".json"):
            with open(os.path.join(out_dir, "runs", fn)) as f:
                runs.append(json.load(f))
    refs = clip_refs(cfg_path, clip_s)
    out = {}
    for key in sorted({(r.get("sched", r["mode"]), r["streams"]) for r in runs}, key=_cond_key):
        rs = sorted([r for r in runs if (r.get("sched", r["mode"]), r["streams"]) == key], key=lambda r: r["rep"])
        L = {k: [] for k in ("e2f", "gw_e2f", "f2l", "e2l", "gap", "first", "lag", "fwait", "freq", "pwait",
                             "pre", "xfer", "gen_p", "gen_f", "post", "pre_in", "util")}
        integ = {"missing": 0, "duplicates": 0, "inversions": 0, "late_partials": 0, "mixing_suspects": 0,
                 "client_errors": 0, "reconnects": 0}
        cer_rows, per_rep, n_p, n_drop, busy, wall, n_int, batch, peak, reserved, sysused, mixed = \
            [], [], 0, 0, 0.0, 0.0, 0, 1, [], [], [], []
        for r in rs:
            ok = [c for c in r["clients"] if "error" not in c]
            integ["client_errors"] += len(r["clients"]) - len(ok)
            run_cer = []
            for c in ok:
                L["e2f"] += c.get("speech_end_to_final_list", [])
                L["gw_e2f"] += c.get("end_to_final_list", [])
                L["f2l"] += [x for x in c.get("label_delay_list", []) if x is not None]
                L["e2l"] += [p["speech_end_to_label_ms"] for p in c.get("label_pairs", [])]
                L["gap"] += c.get("partial_gap_list", [])
                L["first"] += c.get("partial_first_list", [])
                L["lag"] += c.get("partial_lag_list", [])
                fi = c.get("final_integrity", {})
                for k in ("missing", "duplicates", "inversions"):
                    integ[k] += fi.get(k, 0)
                integ["late_partials"] += c.get("late_partials", 0)
                integ["reconnects"] += c.get("reconnects", 0)
                if c["clip"] in refs:
                    run_cer.append({"clip": c["clip"], **score_text(refs[c["clip"]], c.get("text", ""))})
                    sus = mixing_suspects([t for _, t in c.get("final_texts", [])], refs[c["clip"]],
                                          [refs[x["clip"]] for x in ok if x["clip"] != c["clip"] and x["clip"] in refs])
                    integ["mixing_suspects"] += len(sus)
                    mixed += [{"rep": r["rep"], "clip": c["clip"], "text": t} for t in sus]
            calls = r.get("calls") or []
            rb = 0.0
            for c in calls:
                kind = c.get("kind")
                if kind == "interval":
                    n_int += 1
                    continue
                for k, f in (("pre", "pre_ms"), ("xfer", "xfer_ms"), ("post", "post_ms"), ("pre_in", "pre_in_ms")):
                    if c.get(f) is not None:
                        L[k].append(c[f])
                batch = max(batch, c.get("batch", 1))
                if kind == "partial":
                    n_p += 1
                    if c.get("cancelled"):
                        n_drop += 1
                        continue
                    L["pwait"].append(c["wait_ms"])
                    if c.get("gen_ms") is not None:
                        L["gen_p"].append(c["gen_ms"])
                elif kind in ("final", "offline"):
                    if kind == "final":
                        L["fwait"].append(c["wait_ms"])
                        if c.get("req_ms") is not None:
                            L["freq"].append(c["req_ms"])
                        if c.get("gen_ms") is not None:
                            L["gen_f"].append(c["gen_ms"])
                if not c.get("rider"):          # a rider's run_ms is its wait for the leader's GPU call
                    rb += (c.get("run_ms", 0.0) - (c.get("yield_ms") or 0.0)) / 1000
            w = max(r["t1"] - r["t0"], 1e-9)
            busy, wall = busy + rb, wall + w
            L["util"] += [u for t, u in r.get("gpu_util", []) if r["t0"] <= t <= r["t1"]]
            st = r.get("cohere_stats") or {}
            peak.append(st.get("torch_peak_allocated_gb"))
            reserved.append(st.get("torch_reserved_gb"))
            sysused.append(st.get("system_used_gb"))
            cer_rows += run_cer
            fw = [c["wait_ms"] for c in calls if c.get("kind") == "final"]
            per_rep.append({"rep": r["rep"], "final_wait_p50": pct(fw, 0.5),
                            "e2f_p50": pct([x for c in ok for x in c.get("speech_end_to_final_list", [])], 0.5),
                            "lock_occupancy": round(rb / w, 3), "cer": _cer(run_cer)["cer"] if run_cer else None})
        vids = {}
        for x in cer_rows:
            vids.setdefault(x["clip"].split("_")[0], []).append(x)
        out[f"{key[0]}_n{key[1]}"] = {
            "sched": key[0], "streams": key[1], "reps": len(rs),
            "final_wait_ms": _q(L["fwait"]), "final_req_ms": _q(L["freq"]), "partial_wait_ms": _q(L["pwait"]),
            "speech_end_to_final_ms": _q(L["e2f"]), "gateway_end_to_final_ms": _q(L["gw_e2f"]),
            "final_to_label_ms": _q(L["f2l"]), "speech_end_to_label_ms": _q(L["e2l"]),
            "partial_gap_ms": _q(L["gap"], mx=True), "partial_first_ms": _q(L["first"], mx=True),
            "partial_lag_ms": _q(L["lag"]), "partial_calls": n_p, "partial_dropped": n_drop,
            "partial_drop_rate": round(n_drop / n_p, 3) if n_p else None, "interval_changes": n_int,
            "integrity": integ, "mixing_suspect_texts": mixed, "cer": {"total": _cer(cer_rows), "per_video": {k: _cer(v) for k, v in vids.items()}},
            "phases_ms": {"pre_ms": _q(L["pre"]), "xfer_ms": _q(L["xfer"]), "gen_ms_partial": _q(L["gen_p"]),
                          "gen_ms_final": _q(L["gen_f"]), "post_ms": _q(L["post"]), "pre_in_ms": _q(L["pre_in"])},
            "cpu_pre_s_per_run": round(sum(L["pre"]) / 1000 / len(rs), 2),
            "gpu_busy_s_per_run": round(busy / len(rs), 1), "lock_occupancy": round(busy / wall, 3),
            "batch_size_max": batch, "gpu_util_mean": round(float(np.mean(L["util"])), 1) if L["util"] else None,
            "cohere_peak_allocated_gb": max([p for p in peak if p is not None], default=None),
            "cohere_reserved_gb": max([p for p in reserved if p is not None], default=None),
            "system_used_gb_max": max([p for p in sysused if p is not None], default=None),
            "per_rep": per_rep}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(md(out))
    return out


def md(s) -> str:
    def pp(q):
        return f"{q['p50']} / {q['p95']}" if q and q.get("p50") is not None else "-"

    def rng(rows, k):
        xs = [r[k] for r in rows if r.get(k) is not None]
        return f"{min(xs)}–{max(xs)}" if xs else "-"
    L = ["| 조건 | 동시 | 확정 GPU 대기 p50/p95 | 확정 요청→GPU p50/p95 | 임시 GPU 대기 p50/p95 | 말 끝→확정 (VAD 대기 포함) "
         "p50/p95 | 끝 판정→확정 (VAD 대기 제외) p50/p95 | 확정→라벨 p50/p95 | 말 끝→라벨 p50/p95 | 회차별 확정 대기 p50 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for v in s.values():
        L.append(f"| {v['sched']} | {v['streams']} | {pp(v['final_wait_ms'])} | {pp(v['final_req_ms'])} | "
                 f"{pp(v['partial_wait_ms'])} | {pp(v['speech_end_to_final_ms'])} | {pp(v['gateway_end_to_final_ms'])} | "
                 f"{pp(v['final_to_label_ms'])} | {pp(v['speech_end_to_label_ms'])} | {rng(v['per_rep'], 'final_wait_p50')} |")
    L += ["", "| 조건 | 동시 | 갱신 간격 p50/p95/최대 | 최초 표시 p50/p95/최대 | 표시 시점 오디오 나이 p50/p95 | 임시 호출 | "
          "폐기율 | 간격 변경 |", "|---|---|---|---|---|---|---|---|"]
    for v in s.values():
        g, fi = v["partial_gap_ms"], v["partial_first_ms"]
        L.append(f"| {v['sched']} | {v['streams']} | {pp(g)} / {g['max']} | {pp(fi)} / {fi['max']} | "
                 f"{pp(v['partial_lag_ms'])} | {v['partial_calls']} | {v['partial_drop_rate']} | {v['interval_changes']} |")
    L += ["", "| 조건 | 동시 | CER 전체 % | 영상별 CER % | 회차별 CER % | 누락·중복·역전 | 늦은 임시 | 혼입 의심 | 오류·재연결 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for v in s.values():
        i = v["integrity"]
        pv = " · ".join(f"{k} {x['cer']}" for k, x in v["cer"]["per_video"].items())
        L.append(f"| {v['sched']} | {v['streams']} | {v['cer']['total']['cer']} | {pv} | {rng(v['per_rep'], 'cer')} | "
                 f"{i['missing']}·{i['duplicates']}·{i['inversions']} | {i['late_partials']} | {i['mixing_suspects']} | "
                 f"{i['client_errors']}·{i['reconnects']} |")
    L += ["", "| 조건 | 동시 | 전처리 ms p50/p95 | 전송 ms p50/p95 | 생성 ms 임시 p50/p95 | 생성 ms 확정 p50/p95 | "
          "후처리 ms p50/p95 | 잠금 안 재전처리 ms p50 (n) | 회당 CPU 전처리 s | 회당 GPU 점유 s | 잠금 점유율 | 배치 | "
          "torch peak/reserved GB | 시스템 사용 GB | GPU 사용률 평균 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in s.values():
        p = v["phases_ms"]
        L.append(f"| {v['sched']} | {v['streams']} | {pp(p['pre_ms'])} | {pp(p['xfer_ms'])} | {pp(p['gen_ms_partial'])} | "
                 f"{pp(p['gen_ms_final'])} | {pp(p['post_ms'])} | {p['pre_in_ms']['p50']} ({p['pre_in_ms']['n']}) | "
                 f"{v['cpu_pre_s_per_run']} | {v['gpu_busy_s_per_run']} | {v['lock_occupancy']} | {v['batch_size_max']} | "
                 f"{v['cohere_peak_allocated_gb']}/{v['cohere_reserved_gb']} | {v['system_used_gb_max']} | {v['gpu_util_mean']} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--scheds", default=",".join(SCHEDS))
    r.add_argument("--streams", default="1,3,6,9")
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--clip-s", type=int, default=180)
    s = sub.add_parser("summary")
    s.add_argument("out")
    s.add_argument("--cfg", default=CFG)
    s.add_argument("--clip-s", type=int, default=180)
    a = ap.parse_args()
    if a.cmd == "run":
        a.out = os.path.abspath(a.out)
        run(a)
        print(md(summary(a.out, clip_s=a.clip_s)))
    else:
        print(md(summary(os.path.abspath(a.out), a.cfg, a.clip_s)))


if __name__ == "__main__":
    main()
