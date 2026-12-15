"""OFFLINE benchmark (whole utterance in, text out). Run inside the model's venv:

  envs/<model>/bin/python bench/offline_bench.py --model <model>

Method: weights loaded once; 3 warm-up decodes (not counted); then every FLEURS ko dev file, batch size 1.
Each decode is bracketed by torch.cuda.synchronize(), so the time is the real GPU time, not the launch time.
Writes results/<model>/offline.jsonl (one line per file, raw hypothesis kept) and offline_summary.json.
"""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, psutil, soundfile as sf, torch
from common.data import dist, load_fleurs_dev
from common.registry import MODELS, make_engine
from common.textnorm import aggregate, score

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
out_dir = os.path.join(ROOT, "results", args.model); os.makedirs(out_dir, exist_ok=True)
vm0 = psutil.virtual_memory(); used0 = vm0.total - vm0.available
items = load_fleurs_dev(args.limit or None)
t = time.time(); eng = make_engine(args.model); eng.load(os.path.join(ROOT, MODELS[args.model]["dir"])); load_s = time.time() - t
warm, _ = sf.read(items[0][0], dtype="float32")
for _ in range(3):
    eng.transcribe(warm)
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
rows, scores = [], []
with open(os.path.join(out_dir, "offline.jsonl"), "w", encoding="utf-8") as f:
    for i, (wav, ref) in enumerate(items):
        audio, sr = sf.read(wav, dtype="float32"); assert sr == 16000
        hyp, dt = eng.timed_transcribe(audio)
        sc = score(ref, hyp); scores.append(sc)
        row = {"file": os.path.basename(wav), "audio_s": round(len(audio) / sr, 3), "infer_s": round(dt, 4), "ref": ref, "hyp": hyp, "score": sc}
        rows.append(row); f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if i < 3 or i % 50 == 0:
            print(f"[{i}] {row['audio_s']}s in {row['infer_s']}s | {hyp[:70]}", flush=True)
vm = psutil.virtual_memory()
try:
    smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    smi_mb = next((float(l.split(",")[1]) for l in smi.splitlines() if l.split(",")[0].strip() == str(os.getpid())), None)
except Exception:
    smi_mb = None
A = sum(r["audio_s"] for r in rows); T = sum(r["infer_s"] for r in rows)
summary = {"model": args.model, "title": eng.title, "mode": "offline", "files": len(rows), "params": eng.params,
           "cer_pct": aggregate(scores), "audio_total_s": round(A, 1), "infer_total_s": round(T, 2),
           "rtf": round(T / A, 5), "speed_x_realtime": round(A / T, 1),
           "infer_ms_per_utt": dist([1000 * r["infer_s"] for r in rows]), "load_s": round(load_s, 1),
           "memory": {"torch_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                      "torch_reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 2),
                      "process_rss_gb": round(psutil.Process().memory_info().rss / 2**30, 2),
                      "nvidia_smi_process_gb": None if smi_mb is None else round(smi_mb / 1024, 2),
                      "system_used_delta_gb": round((vm.total - vm.available - used0) / 2**30, 2)}}
json.dump(summary, open(os.path.join(out_dir, "offline_summary.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False))
