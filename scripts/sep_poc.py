"""Offline PoC: does separating overlapped speech (MossFormer2_SS_16K) bring back the words the live transcript lost?
Nothing here touches the live services; Cohere runs as its own offline copy (engines/cohere.py, the code of a final).

  envs/analysis/bin/python    scripts/sep_poc.py plan       OUT_DIR CONFIG.json
  envs/mossformer2/bin/python scripts/sep_poc.py separate   OUT_DIR
  envs/cohere/bin/python      scripts/sep_poc.py transcribe OUT_DIR
  envs/analysis/bin/python    scripts/sep_poc.py score      OUT_DIR CONFIG.json

plan       CONFIG = the missing-word analysis config. Overlap conditions CONDS (p1 / p2 / min ms of two-speaker frames,
           Nemotron's full speaker probabilities) x paddings PADS.
           stage 1: every deletion run that is class A under at least one condition (not F/C/D, enough overlap frames
           in its window), window = the run's time span +- padding.
           stage 2: overlap regions found from the probabilities alone (frames with top >= p1 and second >= p2,
           merged across gaps <= 400 ms, kept with >= min ms of overlap frames), +- padding, overlapping windows
           merged; no subtitle and no deletion position is used.
           Windows longer than MAX_S are cut into equal pieces. Identical pieces are shared between conditions.
separate   one-pass separation of every piece (the model's global positional encoding is sinusoidal, so it takes any
           length; the inference config's 2 s segments are stitched without matching the speaker order between
           segments, which would swap speakers inside one output). Input padded and outputs rescaled to the input RMS
           as clearvoice's decode does. The raw output RMS is kept. Records time per piece and peak GPU memory.
           (clearvoice's own ClearVoice() picks the GPU from nvidia-smi memory.used, which GB10 reports as [N/A], and
           silently falls back to the CPU; the network is therefore built here directly from its config.)
transcribe the offline Cohere copy on every piece: the mixture (control) and both separated outputs, with word times.
score      see scripts/sep_score.py (stage 1 = known deletion runs, stage 2 = automatic, Oracle kept apart).
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SR = 16000
CONDS = [(0.5, 0.3, 160), (0.5, 0.5, 160), (0.65, 0.5, 160)]
PADS = [500, 1000, 2000]
MAX_S = 20.0
MERGE_GAP_FRAMES = 5          # 400 ms
FRAME_MS = 80


def ckey(c):
    return f"{c[0]}/{c[1]}/{c[2]}"


def read_wav(path):
    import soundfile as sf
    a, sr = sf.read(path, dtype="float32")
    assert sr == SR and a.ndim == 1, (path, sr, a.shape)
    return a


# ---------------------------------------------------------------- plan

def overlap_regions(P, c) -> list:
    """[(start_ms, end_ms)] of two-speaker regions under condition c, from the probabilities alone."""
    s = np.sort(P, 1)[:, ::-1]
    ov = (s[:, 0] >= c[0]) & (s[:, 1] >= c[1])
    idx = np.flatnonzero(ov)
    out = []
    if not len(idx):
        return out
    a = b = idx[0]
    n = 1
    for k in idx[1:]:
        if k - b <= MERGE_GAP_FRAMES + 1:
            b, n = k, n + 1
        else:
            out.append((a, b, n)); a = b = k; n = 1
    out.append((a, b, n))
    return [(a * FRAME_MS, (b + 1) * FRAME_MS) for a, b, n in out if n * FRAME_MS >= c[2]]


def pad_merge(regions, pad, dur_ms) -> list:
    ws = sorted((max(0, a - pad), min(dur_ms, b + pad)) for a, b in regions)
    out = []
    for a, b in ws:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def pieces(a, b) -> list:
    n = max(1, int(np.ceil((b - a) / (MAX_S * 1000))))
    edges = np.linspace(a, b, n + 1).round().astype(int)
    return [(int(edges[k]), int(edges[k + 1])) for k in range(n)]


def plan(out_dir, cfg_path):
    from scripts.missing_analysis import analyse
    with open(cfg_path) as f:
        cfgs = json.load(f)
    jobs, index = [], {}

    def job(video, a, b):
        key = (video, a, b)
        if key not in index:
            index[key] = f"{video}_{a}_{b}"
            jobs.append({"id": index[key], "video": video, "a": a, "b": b})
        return index[key]

    out = {"conds": [ckey(c) for c in CONDS], "pads": PADS, "videos": {}, "stage1": [], "stage2": {}}
    for cfg in cfgs:
        res = analyse(cfg)
        dur_ms = int(1000 * len(read_wav(os.path.join(ROOT, cfg["wav"]))) / SR)
        out["videos"][cfg["name"]] = {"wav": cfg["wav"], "dur_ms": dur_ms}
        for r in res["runs"]:
            fl = r["flags"]
            fcd = fl["F_bracket"] or fl["F_dup"] or fl["F_nospeech"] or fl["C_gap"] or fl["C_dropped"] or fl["D_cut"]
            hit = [ckey(c) for c in CONDS if fl[f"A@{ckey(c)}"]]
            if fcd or not hit:
                continue
            t0, t1 = r["t0_ms"], r["t1_ms"]
            if t1 - t0 < 240:
                c = (t0 + t1) / 2
                t0, t1 = round(c - 120), round(c + 120)
            win = {}
            for pad in PADS:
                a, b = max(0, t0 - pad), min(dur_ms, t1 + pad)
                win[str(pad)] = [job(cfg["name"], x, y) for x, y in pieces(a, b)]
            out["stage1"].append({"video": cfg["name"], "i0": r["i0"], "i1": r["i1"], "text": r["text"],
                                  "chars": r["chars"], "whole_word": r["whole_word"], "t0_ms": t0, "t1_ms": t1,
                                  "conds": hit, "windows": win})
        for c in CONDS:
            regs = overlap_regions(res["probs"], c)
            for pad in PADS:
                k = f"{ckey(c)}@{pad}"
                ws = pad_merge(regs, pad, dur_ms)
                out["stage2"].setdefault(k, {})[cfg["name"]] = {
                    "regions": len(regs), "region_s": round(sum(b - a for a, b in regs) / 1000, 1),
                    "windows": [[x, y, job(cfg["name"], x, y)] for a, b in ws for x, y in pieces(a, b)]}
    out["jobs"] = jobs
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "plan.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False)
    tot = sum(j["b"] - j["a"] for j in jobs) / 1000
    print(f"stage1 runs {len(out['stage1'])}, jobs {len(jobs)}, audio {tot:.0f} s")
    for k, v in out["stage2"].items():
        print(k, {n: (x["regions"], x["region_s"], len(x["windows"])) for n, x in v.items()})


# ---------------------------------------------------------------- separate (envs/mossformer2)

def load_mossformer2(ckpt_dir):
    import torch
    from clearvoice.models.mossformer2_ss.mossformer2 import MossFormer2_SS_16K
    from clearvoice.network_wrapper import network_wrapper
    w = network_wrapper()
    w.model_name = "MossFormer2_SS_16K"
    w.load_args_ss()
    args = w.args
    model = MossFormer2_SS_16K(args).model
    with open(os.path.join(ckpt_dir, "last_best_checkpoint")) as f:
        name = f.readline().strip()
    ck = torch.load(os.path.join(ckpt_dir, name), map_location="cpu", weights_only=True)
    ck = ck.get("model", ck)
    state, loaded = model.state_dict(), 0
    for k in state:                          # same key matching as clearvoice's _load_model
        for cand in (k, k.replace("module.", ""), "module." + k):
            if cand in ck and ck[cand].shape == state[k].shape:
                state[k] = ck[cand]; loaded += 1
                break
    assert loaded == len(state), f"loaded {loaded}/{len(state)} tensors"
    model.load_state_dict(state)
    return model.cuda().eval(), args


def separate_one(model, audio, args):
    """clearvoice decode_one_audio_mossformer2_ss_16k without segmentation: same padding and RMS rescale."""
    import torch
    window = int(args.sampling_rate * args.decode_window)
    stride = int(window * 0.75)
    t = len(audio)
    if t < window:
        x = np.concatenate([audio, np.zeros(window - t, np.float32)])
    elif t < window + stride:
        x = np.concatenate([audio, np.zeros(window + stride - t, np.float32)])
    elif (t - window) % stride:
        x = np.concatenate([audio, np.zeros(t - (t - window) // stride * stride, np.float32)])
    else:
        x = audio
    with torch.inference_mode():
        outs = model(torch.from_numpy(np.ascontiguousarray(x, np.float32))[None].cuda())
    raw = np.stack([o[0, :t].float().cpu().numpy() for o in outs])
    rms_in = float(np.sqrt((audio ** 2).mean()) + 1e-9)
    rms_raw = np.sqrt((raw ** 2).mean(1)) + 1e-9
    return (raw / rms_raw[:, None] * rms_in).astype(np.float32), rms_raw, rms_in


def separate(out_dir):
    import torch
    with open(os.path.join(out_dir, "plan.json")) as f:
        p = json.load(f)
    sep_dir = os.path.join(out_dir, "sep")
    os.makedirs(sep_dir, exist_ok=True)
    model, args = load_mossformer2(os.path.join(ROOT, "models", "MossFormer2_SS_16K"))
    wavs = {n: read_wav(os.path.join(ROOT, v["wav"])) for n, v in p["videos"].items()}
    warm = wavs[next(iter(wavs))][:SR * 4]
    for _ in range(3):
        separate_one(model, warm, args)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for k, j in enumerate(p["jobs"]):
        path = os.path.join(sep_dir, j["id"] + ".npz")
        if os.path.exists(path):
            continue
        audio = wavs[j["video"]][j["a"] * SR // 1000:j["b"] * SR // 1000]
        torch.cuda.synchronize()
        t = time.perf_counter()
        outs, rms_raw, rms_in = separate_one(model, audio, args)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        np.savez_compressed(path, out=outs.astype(np.float16), rms_raw=rms_raw, rms_in=rms_in)
        times.append({"id": j["id"], "audio_s": len(audio) / SR, "sep_s": round(dt, 4)})
        if k % 200 == 0:
            print(f"{k}/{len(p['jobs'])}", flush=True)
    st = {"pieces": len(times), "audio_s": round(sum(x["audio_s"] for x in times), 1),
          "sep_s": round(sum(x["sep_s"] for x in times), 2),
          "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
          "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
          "torch": torch.__version__, "device": torch.cuda.get_device_name(0), "times": times}
    st["rtf"] = round(st["sep_s"] / max(st["audio_s"], 1e-9), 4)
    with open(os.path.join(out_dir, "sep_stats.json"), "w") as f:
        json.dump(st, f)
    print({k: v for k, v in st.items() if k != "times"})


# ---------------------------------------------------------------- transcribe (envs/cohere)

def transcribe(out_dir):
    import torch
    from common.registry import MODELS
    from engines.cohere import CohereEngine
    with open(os.path.join(out_dir, "plan.json")) as f:
        p = json.load(f)
    eng = CohereEngine()
    eng.load(os.path.join(ROOT, MODELS["cohere"]["dir"]))
    wavs = {n: read_wav(os.path.join(ROOT, v["wav"])) for n, v in p["videos"].items()}
    for _ in range(3):
        eng.transcribe(wavs[next(iter(wavs))][:SR * 4], words=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    path = os.path.join(out_dir, "asr.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {json.loads(line)["id"] for line in f}
    t_all, n_calls, audio_all = 0.0, 0, 0.0
    with open(path, "a") as fo:
        for k, j in enumerate(p["jobs"]):
            if j["id"] in done:
                continue
            mix = wavs[j["video"]][j["a"] * SR // 1000:j["b"] * SR // 1000]
            z = np.load(os.path.join(out_dir, "sep", j["id"] + ".npz"))
            rec = {"id": j["id"]}
            for name, audio in (("mix", mix), ("s1", z["out"][0]), ("s2", z["out"][1])):
                torch.cuda.synchronize()
                t = time.perf_counter()
                text, words = eng.transcribe(np.asarray(audio, np.float32), words=True)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t
                rec[name] = {"text": text, "words": words, "s": round(dt, 4)}
                t_all += dt; n_calls += 1; audio_all += len(audio) / SR
            rec["rms_raw"] = [float(x) for x in z["rms_raw"]]
            rec["rms_in"] = float(z["rms_in"])
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if k % 200 == 0:
                print(f"{k}/{len(p['jobs'])}", flush=True)
    st = {"calls": n_calls, "audio_s": round(audio_all, 1), "asr_s": round(t_all, 2),
          "rtf": round(t_all / max(audio_all, 1e-9), 4),
          "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
          "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3)}
    with open(os.path.join(out_dir, "asr_stats.json"), "w") as f:
        json.dump(st, f)
    print(st)


def main(argv):
    cmd, out_dir = argv[1], os.path.abspath(argv[2])
    if cmd == "plan":
        plan(out_dir, argv[3])
    elif cmd == "separate":
        separate(out_dir)
    elif cmd == "transcribe":
        transcribe(out_dir)
    elif cmd == "score":
        from scripts.sep_score import score
        score(out_dir, argv[3])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
