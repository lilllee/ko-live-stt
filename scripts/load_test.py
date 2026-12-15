"""Concurrent meeting streams through the gateway (cohere + diar, the meeting page's path), per speaker-split mode.

  envs/gateway/bin/python scripts/load_test.py run OUT_DIR [--streams 1,3,6,9] [--reps 3] [--modes words,retx]
                                                         [--clip-s 180]
  envs/gateway/bin/python scripts/load_test.py summary OUT_DIR

run: cuts 9 distinct clips (lz / l7 / yeai x 3 consecutive pieces of --clip-s seconds) into OUT_DIR/clips, then for
each repetition, mode and stream count restarts the gateway with STT_SPEAKER_SPLIT=mode (only when the mode changes)
and streams the first N clips at real time with scripts/stream_client.py --diar. Per run it saves OUT_DIR/runs/
<mode>_n<N>_r<rep>.json: the clients' summaries, every cohere model call (GET /calls: kind partial/final/offline,
wait_ms = queue for the GPU lock, run_ms), GPU utilisation every 0.5 s and per-process GPU memory every 2 s
(nvidia-smi), and cohere's /stats. A run file that already exists is never overwritten (re-running resumes).
Repetitions are the outer loop so slow drift of the machine spreads over every condition.

summary: pools the raw per-utterance values of all runs of a condition, then takes percentiles (same pct() as
stream_client). Writes OUT_DIR/summary.json and OUT_DIR/summary.md.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time

import httpx
import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.stream_client import pct  # noqa: E402

SOURCES = [("lz", "results/diar_compare/wav/lz_0-600.wav"), ("l7", "results/diar_compare/wav/l7_600-1200.wav"),
           ("yeai", "results/diar_compare/wav/yeai_600-1200.wav")]
COHERE, GATEWAY_PORT = "http://127.0.0.1:8115", 8003
PY = os.path.join(ROOT, "envs", "gateway", "bin", "python")


def make_clips(out_dir, clip_s) -> list:
    d = os.path.join(out_dir, "clips")
    os.makedirs(d, exist_ok=True)
    paths = []
    for k in range(3):
        for name, src in SOURCES:
            p = os.path.join(d, f"{name}_{k}.wav")
            if not os.path.exists(p):
                a, sr = sf.read(os.path.join(ROOT, src), dtype="int16")
                assert sr == 16000 and len(a) >= (k + 1) * clip_s * sr, (src, sr, len(a))
                sf.write(p, a[k * clip_s * sr:(k + 1) * clip_s * sr], sr, subtype="PCM_16")
            paths.append(p)
    return paths


def service_pids() -> dict:
    out = {}
    for n in ("cohere", "diar", "gateway", "qwen_ko"):
        try:
            with open(os.path.join(ROOT, "run", f"{n}.pid")) as f:
                out[int(f.read().strip())] = n
        except (OSError, ValueError):
            pass
    return out


class GpuSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.util, self.mem, self.stop_ev = [], [], threading.Event()
        self.pids = service_pids()

    def run(self):
        k = 0
        while not self.stop_ev.is_set():
            t = time.time()
            try:
                u = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5).stdout.strip()
                self.util.append([round(t, 2), float(u.splitlines()[0])])
                if k % 4 == 0:
                    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                        "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                       timeout=5).stdout
                    row = {}
                    for line in q.strip().splitlines():
                        pid, mib = [x.strip() for x in line.split(",")]
                        if int(pid) in self.pids:
                            row[self.pids[int(pid)]] = float(mib)
                    self.mem.append([round(t, 2), row])
            except (subprocess.SubprocessError, ValueError, IndexError):
                pass
            k += 1
            self.stop_ev.wait(max(0.0, 0.5 - (time.time() - t)))


def restart_gateway(mode):
    subprocess.run([os.path.join(ROOT, "scripts", "svc.sh"), "stop", "gateway"], cwd=ROOT, check=False)
    r = subprocess.run([os.path.join(ROOT, "scripts", "svc.sh"), "start", "gateway"], cwd=ROOT,
                       env={**os.environ, "STT_SPEAKER_SPLIT": mode})
    if r.returncode != 0:
        raise SystemExit(f"gateway did not start in mode {mode}")
    for _ in range(60):
        try:
            socket.create_connection(("127.0.0.1", GATEWAY_PORT), 1).close()
            break
        except OSError:
            time.sleep(0.5)
    time.sleep(2)


def one_run(path, mode, n, rep, clips, out_dir):
    httpx.get(f"{COHERE}/calls", params={"reset": 1}, timeout=10)
    httpx.post(f"{COHERE}/reset_peak", timeout=10)
    g = GpuSampler()
    g.start()
    t0 = time.time()
    procs = []
    for c in clips[:n]:
        err = open(os.path.join(out_dir, "runs", f"{mode}_n{n}_r{rep}.{os.path.basename(c)}.err"), "w")
        procs.append((c, subprocess.Popen([PY, os.path.join(ROOT, "scripts", "stream_client.py"), c, "--model", "cohere",
                                           "--diar", "--tail", "120"], cwd=ROOT, stdout=subprocess.PIPE, stderr=err,
                                          text=True), err))
    clients = []
    for c, p, err in procs:
        out, _ = p.communicate()
        err.close()
        try:
            clients.append({"clip": os.path.basename(c), **json.loads(out)})
        except json.JSONDecodeError:
            clients.append({"clip": os.path.basename(c), "error": f"exit {p.returncode}", "stdout": out[-2000:]})
    t1 = time.time()
    g.stop_ev.set()
    g.join()
    calls = httpx.get(f"{COHERE}/calls", params={"reset": 1}, timeout=30).json()["calls"]
    stats = httpx.get(f"{COHERE}/stats", timeout=10).json()
    rec = {"mode": mode, "streams": n, "rep": rep, "t0": t0, "t1": t1, "clients": clients, "calls": calls,
           "gpu_util": g.util, "gpu_mem_mib": g.mem, "cohere_stats": stats}
    with open(path + ".tmp", "w") as f:
        json.dump(rec, f, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def run(a):
    clips = make_clips(a.out, a.clip_s)
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)
    streams = [int(x) for x in a.streams.split(",")]
    current = None
    for rep in range(1, a.reps + 1):
        for mode in a.modes.split(","):
            for n in streams:
                path = os.path.join(a.out, "runs", f"{mode}_n{n}_r{rep}.json")
                if os.path.exists(path):
                    continue
                if mode != current:
                    restart_gateway(mode)
                    current = mode
                print(f"== {time.strftime('%H:%M:%S')} {mode} n={n} rep={rep}", flush=True)
                one_run(path, mode, n, rep, clips, a.out)
    if current != "words":
        restart_gateway("words")                  # leave the default mode running


def _q(xs):
    return {"p50": pct(xs, 0.5), "p95": pct(xs, 0.95), "n": len(xs)}


def summary(out_dir) -> dict:
    runs = []
    for fn in sorted(os.listdir(os.path.join(out_dir, "runs"))):
        if fn.endswith(".json"):
            with open(os.path.join(out_dir, "runs", fn)) as f:
                runs.append(json.load(f))
    out = {}
    for key in sorted({(r["mode"], r["streams"]) for r in runs}, key=lambda k: (k[0], k[1])):
        rs = [r for r in runs if (r["mode"], r["streams"]) == key]
        e2f, f2l, e2l, per_rep = [], [], [], []
        calls = {k: [] for k in ("partial", "final", "offline")}
        util, mem, peak, n_err, reconnects, extra, finals, audio_min = [], {}, [], 0, 0, 0, 0, 0.0
        for r in rs:
            ok = [c for c in r["clients"] if "error" not in c]
            n_err += len(r["clients"]) - len(ok)
            re2f = [x for c in ok for x in c.get("speech_end_to_final_list", [])]
            re2l = [p["speech_end_to_label_ms"] for c in ok for p in c.get("label_pairs", [])]
            e2f += re2f; e2l += re2l
            f2l += [x for c in ok for x in c.get("label_delay_list", []) if x is not None]
            per_rep.append({"rep": r["rep"], "e2f_p50": pct(re2f, 0.5), "e2f_p95": pct(re2f, 0.95),
                            "e2l_p50": pct(re2l, 0.5), "e2l_p95": pct(re2l, 0.95)})
            reconnects += sum(c.get("reconnects", 0) for c in ok)
            extra += sum(c.get("extra_asr_calls", 0) for c in ok)
            finals += sum(c.get("n_original_finals", 0) for c in ok)
            audio_min += sum(c.get("audio_s", 0) for c in ok) / 60
            for c in r["calls"] or []:
                calls.setdefault(c["kind"], []).append(c)
            util += [u for t, u in r["gpu_util"] if r["t0"] <= t <= r["t1"]]
            for t, row in r["gpu_mem_mib"]:
                for name, mib in row.items():
                    mem[name] = max(mem.get(name, 0), mib)
            peak.append(r["cohere_stats"].get("torch_peak_allocated_gb"))
        kinds = {}
        for k, cs in calls.items():
            if cs:
                kinds[k] = {"calls_per_run": round(len(cs) / len(rs), 1),
                            "calls_per_stream_min": round(len(cs) / max(audio_min, 1e-9), 1),
                            "audio_s_mean": round(float(np.mean([c["audio_s"] for c in cs])), 2),
                            "wait_ms": _q([c["wait_ms"] for c in cs]), "run_ms": _q([c["run_ms"] for c in cs]),
                            "gpu_busy_s_per_run": round(sum(c["run_ms"] for c in cs) / 1000 / len(rs), 1)}
        out[f"{key[0]}_n{key[1]}"] = {
            "mode": key[0], "streams": key[1], "reps": len(rs), "client_errors": n_err, "reconnects": reconnects,
            "original_finals_per_run": round(finals / len(rs), 1),
            "speech_end_to_final_ms": _q(e2f), "final_to_label_ms": _q(f2l), "speech_end_to_label_ms": _q(e2l),
            "per_rep": per_rep, "extra_asr_calls_per_run": round(extra / len(rs), 1), "asr_calls": kinds,
            "gpu_util_pct": {"mean": round(float(np.mean(util)), 1) if util else None, **_q(util)},
            "gpu_mem_max_mib": mem, "cohere_torch_peak_gb_max": max([p for p in peak if p is not None], default=None)}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(md(out))
    return out


def md(s) -> str:
    def pp(q):
        return f"{q['p50']} / {q['p95']}" if q and q.get("p50") is not None else "-"

    def rng(rows, k):
        xs = [r[k] for r in rows if r[k] is not None]
        return f"{min(xs)}–{max(xs)}" if xs else "-"
    L = ["| 모드 | 동시 | 말 끝→확정 p50/p95 | 확정→라벨 p50/p95 | 말 끝→라벨 p50/p95 | 회차별 말 끝→확정 p50 | "
         "회차별 말 끝→라벨 p50 | GPU 사용률 평균/p95 | 오류·재연결 |", "|---|---|---|---|---|---|---|---|---|"]
    for v in s.values():
        u = v["gpu_util_pct"]
        L.append(f"| {v['mode']} | {v['streams']} | {pp(v['speech_end_to_final_ms'])} | {pp(v['final_to_label_ms'])} | "
                 f"{pp(v['speech_end_to_label_ms'])} | {rng(v['per_rep'], 'e2f_p50')} | {rng(v['per_rep'], 'e2l_p50')} | "
                 f"{u['mean']} / {u['p95']} | {v['client_errors']}·{v['reconnects']} |")
    L += ["", "| 모드 | 동시 | 종류 | 회당 호출 | 스트림·분당 | 평균 오디오 s | 대기 p50/p95 ms | 실행 p50/p95 ms | 회당 GPU 점유 s |",
          "|---|---|---|---|---|---|---|---|---|"]
    for v in s.values():
        for k, c in v["asr_calls"].items():
            L.append(f"| {v['mode']} | {v['streams']} | {k} | {c['calls_per_run']} | {c['calls_per_stream_min']} | "
                     f"{c['audio_s_mean']} | {pp(c['wait_ms'])} | {pp(c['run_ms'])} | {c['gpu_busy_s_per_run']} |")
    L += ["", "| 모드 | 동시 | cohere GPU 메모리 최대 MiB | diar MiB | cohere torch peak GB |", "|---|---|---|---|---|"]
    for v in s.values():
        m = v["gpu_mem_max_mib"]
        L.append(f"| {v['mode']} | {v['streams']} | {m.get('cohere')} | {m.get('diar')} | {v['cohere_torch_peak_gb_max']} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--streams", default="1,3,6,9")
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--modes", default="words,retx")
    r.add_argument("--clip-s", type=int, default=180)
    s = sub.add_parser("summary")
    s.add_argument("out")
    a = ap.parse_args()
    if a.cmd == "run":
        a.out = os.path.abspath(a.out)
        run(a)
        print(json.dumps(summary(a.out), ensure_ascii=False, indent=1)[:4000])
    else:
        print(md(summary(os.path.abspath(a.out))))


if __name__ == "__main__":
    main()
