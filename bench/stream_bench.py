"""STREAMING benchmark through the real WebSocket worker (same path the web UI uses).

  python bench/stream_bench.py --model nemotron --mode accuracy            # all files, det=1, as fast as possible
  python bench/stream_bench.py --model nemotron --mode latency --conc 8    # real-time paced, N concurrent streams

accuracy  audio is pushed unpaced with det=1 (the worker then performs exactly the decodes a real-time
          stream would have triggered), one stream at a time. Gives the streaming CER of all 226 files.
latency   audio is paced in real time in 100 ms frames; `conc` streams run at once (one connection each).
          first_partial_ms  = first audio frame sent -> first non-empty partial received
          final_ms          = "end" sent (right after the last frame) -> final received
          partial_lag_ms    = at each partial: audio already sent - audio position that partial covers
                              (how far the text on screen trails the microphone)
Writes results/<model>/stream_<tag>.jsonl and stream_<tag>_summary.json.
"""
import argparse, asyncio, json, os, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, soundfile as sf, websockets
from common.data import dist, load_fleurs_dev
from common.registry import MODELS
from common.textnorm import aggregate, score

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--mode", choices=["accuracy", "latency"], required=True)
ap.add_argument("--conc", type=int, default=1); ap.add_argument("--files", type=int, default=0)
ap.add_argument("--frame_ms", type=int, default=100); ap.add_argument("--tag", default="")
args = ap.parse_args()
port = MODELS[args.model]["port"]; base = f"http://127.0.0.1:{port}"
det = args.mode == "accuracy"
url = f"ws://127.0.0.1:{port}/ws" + ("?det=1" if det else "")
n_files = args.files or (0 if det else (32 if args.conc > 2 else 32))
items = load_fleurs_dev(n_files or None)
if not det and len(items) < args.conc:
    items = (items * args.conc)[: args.conc]
FR = 16 * args.frame_ms


def http(path, post=False):
    return json.load(urllib.request.urlopen(urllib.request.Request(base + path, method="POST" if post else "GET"), timeout=30))


async def one(wav, ref):
    audio, sr = sf.read(wav, dtype="float32"); pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    r = {"file": os.path.basename(wav), "audio_s": round(len(pcm) / sr, 3), "ref": ref, "partials": 0}
    async with websockets.connect(url, max_size=None, ping_interval=None) as ws:
        json.loads(await ws.recv())
        st = {"sent": 0, "t0": None, "t_end": None, "first": None, "lags": [], "final": None}

        async def recv():
            async for m in ws:
                e = json.loads(m); now = time.perf_counter()
                if e["type"] == "partial" and e["text"].strip():
                    r["partials"] += 1
                    if st["first"] is None:
                        st["first"] = now - st["t0"]; r["first_partial_audio_ms"] = e["audio_ms"]
                    if st["t_end"] is None:
                        st["lags"].append(1000 * st["sent"] / 16000 - e["audio_ms"])
                elif e["type"] == "final":
                    st["final"] = (now, e); return
                elif e["type"] == "error":
                    r["error"] = e["message"]
        task = asyncio.create_task(recv())
        st["t0"] = time.perf_counter()
        for i in range(0, len(pcm), FR):
            await ws.send(pcm[i:i + FR].tobytes()); st["sent"] = min(i + FR, len(pcm))
            if not det:
                await asyncio.sleep(max(0, st["t0"] + (i + FR) / 16000 - time.perf_counter()))
        st["t_end"] = time.perf_counter()
        await ws.send(json.dumps({"type": "end"}))
        await asyncio.wait_for(task, 600)
        now, e = st["final"]
        r.update(hyp=e["text"], final_ms=round(1000 * (now - st["t_end"]), 1), server_finalize_ms=e["finalize_ms"],
                 compute_ms=e["compute_ms"], rtf=e["rtf"], wall_s=round(now - st["t0"], 3),
                 first_partial_ms=None if st["first"] is None else round(1000 * st["first"], 1),
                 partial_lag_ms=[round(x) for x in st["lags"]], score=score(ref, e["text"]))
    return r


async def main():
    http("/reset_peak", post=True)
    q = asyncio.Queue()
    for it in items:
        q.put_nowait(it)
    rows = []

    async def lane():
        while not q.empty():
            wav, ref = q.get_nowait()
            try:
                rows.append(await one(wav, ref))
            except Exception as ex:
                rows.append({"file": os.path.basename(wav), "ref": ref, "hyp": "", "error": repr(ex), "score": score(ref, "")})
            if len(rows) % 25 == 0:
                print(f"  {len(rows)}/{len(items)}", flush=True)
    t = time.perf_counter()
    await asyncio.gather(*[lane() for _ in range(args.conc)])
    wall = time.perf_counter() - t
    stats = http("/stats")
    tag = args.tag or (args.mode if det else f"latency_c{args.conc}")
    out = os.path.join(ROOT, "results", args.model); os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"stream_{tag}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = [r for r in rows if "error" not in r]
    A = sum(r["audio_s"] for r in ok)
    lags = [x for r in ok for x in r["partial_lag_ms"]]
    summary = {"model": args.model, "mode": "stream_" + args.mode, "paced_realtime": not det, "concurrency": args.conc,
               "files": len(rows), "errors": len(rows) - len(ok), "cer_pct": aggregate([r["score"] for r in rows]),
               "audio_total_s": round(A, 1), "wall_s": round(wall, 1),
               "compute_rtf_per_stream": round(sum(r["compute_ms"] for r in ok) / 1000 / max(A, 1e-9), 4),
               "first_partial_ms": dist([r["first_partial_ms"] for r in ok]), "final_ms": dist([r["final_ms"] for r in ok]),
               "partial_lag_ms": dist(lags), "partials_per_utt": round(sum(r["partials"] for r in ok) / max(len(ok), 1), 1),
               "no_partial_utts": sum(1 for r in ok if r["first_partial_ms"] is None),
               "worker": {k: stats[k] for k in ("torch_peak_allocated_gb", "torch_reserved_gb", "process_rss_gb", "system_used_gb")}}
    if not det:   # a stream "keeps up" when its final arrives within 1 s of the end of its audio
        summary["streams_final_within_1s_pct"] = round(100 * sum(1 for r in ok if r["final_ms"] <= 1000) / max(len(rows), 1), 1)
    json.dump(summary, open(os.path.join(out, f"stream_{tag}_summary.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))

asyncio.run(main())
