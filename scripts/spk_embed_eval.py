"""ReDimNet2 speaker-embedding evaluation against a human diarization reference (Phase 4-2, 2026-12-15).

  PYTHONPATH=<redimnet2 clone> envs/cohere/bin/python scripts/spk_embed_eval.py verify OUT_DIR --wav W --truth T.json \\
      [--genders A=M,B=F,...] [--models b3-vox2,b3-vb2+vox2+cnc2_v0,b6-vb2+vox2+cnc2_v0] [--windows 0.5,1,1.5,2,3,5,6]
  PYTHONPATH=<redimnet2 clone> envs/cohere/bin/python scripts/spk_embed_eval.py diar OUT_DIR --wav W --truth T.json \\
      --d0 NAME=HYP.json [--d0 NAME=HYP.json ...] --model b3-vb2+vox2+cnc2_v0 --thr 0.3 [--margin 0.1]

verify: one centered window per human-confirmed single-speaker segment (segments shorter than the window are
missing, never padded or repeated); same- vs different-speaker cosine scores, ROC-AUC, EER, and FAR/FRR on the
second half of the recording at the threshold picked on the first half; same-gender pairs when genders are given;
GPU/CPU latency after warm-up. No embedding leaves the process: only aggregate numbers are written.

diar: D0 = given diarization outputs; D1 = ReDimNet2 windows (2 s / 0.5 s hop) over D0's speech regions clustered on
their own (auto speaker count by distance threshold, plus oracle count as a diagnostic); D2 = D0 boundaries kept,
only segments whose embedding clearly prefers another D0 speaker are relabeled. DER with collar 0 (overlap scored)
and collar 0.25 s, split into miss / false alarm / confusion (scripts/diar_score.der mapping rules).

The redimnet2 package is imported from PYTHONPATH (git clone outside this repo); no venv is modified."""
import argparse
import csv
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.diar_score import STEP_MS, _frames  # noqa: E402

SR = 16000
MODELS = ["b3-vox2", "b3-vb2+vox2+cnc2_v0", "b6-vb2+vox2+cnc2_v0"]
WINDOWS_S = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 6.0]


# ---- reference handling -------------------------------------------------------------------------------------
def solo_pieces(truth, min_ms=100):
    """(segment index, start_ms, end_ms) of the parts of every segment that no other speaker's segment covers."""
    out = []
    for si, s in enumerate(truth):
        pieces = [[s["start_ms"], s["end_ms"]]]
        for o in truth:
            if o["speaker"] == s["speaker"] or o["end_ms"] <= s["start_ms"] or o["start_ms"] >= s["end_ms"]:
                continue
            nxt = []
            for a, b in pieces:
                if o["end_ms"] <= a or o["start_ms"] >= b:
                    nxt.append([a, b]); continue
                if a < o["start_ms"]:
                    nxt.append([a, o["start_ms"]])
                if o["end_ms"] < b:
                    nxt.append([o["end_ms"], b])
            pieces = nxt
        out += [(si, a, b) for a, b in pieces if b - a >= min_ms]
    return out


def solo_segments(truth, min_ms=100):
    """The parts of every segment that no other speaker's segment covers (same-speaker overlap is fine). A segment
    interrupted by someone else splits into pieces; pieces shorter than min_ms are dropped."""
    return [{"start_ms": a, "end_ms": b, "speaker": truth[i]["speaker"]} for i, a, b in solo_pieces(truth, min_ms)]


def centered_windows(segs, win_ms):
    """One window of win_ms centered in every segment at least that long; shorter segments are left out."""
    out = []
    for i, s in enumerate(segs):
        d = s["end_ms"] - s["start_ms"]
        if d < win_ms:
            continue
        a = s["start_ms"] + (d - win_ms) // 2
        out.append({"start_ms": a, "end_ms": a + win_ms, "speaker": s["speaker"], "seg": i})
    return out


def time_split(segs, total_ms):
    """Development / evaluation halves by time (a segment belongs to the half holding its midpoint)."""
    mid = total_ms / 2
    dev = [s for s in segs if (s["start_ms"] + s["end_ms"]) / 2 < mid]
    ev = [s for s in segs if (s["start_ms"] + s["end_ms"]) / 2 >= mid]
    return dev, ev


# ---- scores ---------------------------------------------------------------------------------------------------
def pair_scores(E, labels, mask=None):
    """Cosine scores of all window pairs (rows of E are unit vectors) split into same- and different-speaker."""
    S = E @ E.T
    same, diff = [], []
    for i, j in itertools.combinations(range(len(labels)), 2):
        if mask is not None and not mask(i, j):
            continue
        (same if labels[i] == labels[j] else diff).append(float(S[i, j]))
    return np.array(same), np.array(diff)


def roc_auc(same, diff):
    """P(same-score > diff-score), ties count half (Mann-Whitney)."""
    if not len(same) or not len(diff):
        return None
    d = np.sort(diff)
    gt = np.searchsorted(d, same, side="left")
    ge = np.searchsorted(d, same, side="right")
    return float((gt + 0.5 * (ge - gt)).sum() / (len(same) * len(diff)))


def eer(same, diff):
    """Equal error rate and its threshold (score >= thr means 'same speaker')."""
    if not len(same) or not len(diff):
        return None, None
    ths = np.unique(np.concatenate([same, diff, [np.inf]]))
    best = (2.0, 0.0, None)
    for t in ths:
        far = float((diff >= t).mean())
        frr = float((same < t).mean())
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2, float(t) if np.isfinite(t) else float(ths[-2]))
    return best[1], best[2]


def far_frr(same, diff, thr):
    far = float((diff >= thr).mean()) if len(diff) else None
    frr = float((same < thr).mean()) if len(same) else None
    return far, frr


# ---- diarization scoring with a collar -----------------------------------------------------------------------
def der_collar(ref, hyp, collar_ms=0):
    """Frame DER (10 ms), overlap scored, best one-to-one speaker mapping (as scripts/diar_score.der); frames within
    collar_ms of a reference boundary are not scored."""
    n = max([s["end_ms"] for s in ref + hyp] or [0]) // STEP_MS + 1
    R, H = _frames(ref, n), _frames(hyp, n)
    keep = np.ones(n, bool)
    if collar_ms:
        c = collar_ms // STEP_MS
        for s in ref:
            for b in (s["start_ms"] // STEP_MS, -(-s["end_ms"] // STEP_MS)):
                keep[max(0, b - c): min(n, b + c)] = False
    rs = sorted({s["speaker"] for s in ref})
    hs = sorted({s["speaker"] for s in hyp})
    co = {(h, r): 0 for h in hs for r in rs}
    for i, (rf, hf) in enumerate(zip(R, H)):
        if keep[i]:
            for h in hf:
                for r in rf:
                    co[(h, r)] += 1
    best, best_map = -1, {}
    if hs and rs:
        if len(hs) <= len(rs):
            cands = (dict(zip(hs, p)) for p in itertools.permutations(rs, len(hs)))
        else:
            cands = ({h: r for h, r in zip(p, rs)} for p in itertools.permutations(hs, len(rs)))
        for m in cands:
            v = sum(co[(h, r)] for h, r in m.items())
            if v > best:
                best, best_map = v, m
    miss = fa = conf = total = 0
    for i, (rf, hf) in enumerate(zip(R, H)):
        if not keep[i]:
            continue
        nr, nh = len(rf), len(hf)
        correct = sum(1 for h in hf if best_map.get(h) in rf)
        total += nr
        miss += max(0, nr - nh)
        fa += max(0, nh - nr)
        conf += min(nr, nh) - correct
    pct = (lambda x: round(100.0 * x / total, 2)) if total else (lambda x: 0.0)
    return {"der": pct(miss + fa + conf), "miss": pct(miss), "fa": pct(fa), "conf": pct(conf),
            "n_ref_spk": len(rs), "n_hyp_spk": len(hs), "mapping": best_map, "collar_ms": collar_ms}


# ---- D2: relabel only clear cases --------------------------------------------------------------------------
def relabel_uncertain(segs, emb, margin=0.1, min_ms=1000):
    """segs: D0 segments; emb: {index: unit vector or None}. Centroids per D0 label come from the embedded
    segments; a segment moves to another label only when its cosine to that centroid beats its own label's
    centroid by `margin`. Segments shorter than min_ms or without an embedding keep their label."""
    labels = sorted({s["speaker"] for s in segs})
    cents = {}
    for lab in labels:
        vs = [emb[i] for i, s in enumerate(segs) if s["speaker"] == lab and emb.get(i) is not None]
        if vs:
            c = np.mean(vs, axis=0)
            cents[lab] = c / (np.linalg.norm(c) + 1e-9)
    out, changed = [], []
    for i, s in enumerate(segs):
        new = dict(s)
        e = emb.get(i)
        if e is not None and s["end_ms"] - s["start_ms"] >= min_ms and s["speaker"] in cents and len(cents) > 1:
            own = float(e @ cents[s["speaker"]])
            other, best = s["speaker"], own
            for lab, c in cents.items():
                v = float(e @ c)
                if lab != s["speaker"] and v > best:
                    other, best = lab, v
            if other != s["speaker"] and best - own >= margin:
                new["speaker"] = other
                changed.append(i)
        out.append(new)
    return out, changed


def centroid_agreement(segs, emb, leave_one_out=False):
    """How many embedded segments are nearest to their own label's centroid, whatever the margin (D2 reports only
    moves past its margin). leave_one_out: the segment itself is not part of its label's centroid; a label with no
    other embedded segment then has none (no_own_centroid, not counted as agreeing or not)."""
    idx = [i for i in range(len(segs)) if emb.get(i) is not None]
    labels = sorted({segs[i]["speaker"] for i in idx})
    unit = lambda v: v / (np.linalg.norm(v) + 1e-9)
    nearest_own, other, no_own, gaps = 0, [], 0, []
    for i in idx:
        cents = {}
        for lab in labels:
            vs = [emb[j] for j in idx if segs[j]["speaker"] == lab and not (leave_one_out and j == i)]
            if vs:
                cents[lab] = float(emb[i] @ unit(np.mean(vs, axis=0)))
        own = cents.pop(segs[i]["speaker"], None)
        if own is None:
            no_own += 1
            continue
        if not cents:
            nearest_own += 1
            continue
        gaps.append(own - max(cents.values()))
        if gaps[-1] >= 0:
            nearest_own += 1
        else:
            other.append(i)
    return {"n": len(idx), "n_labels_with_centroid": len(labels), "nearest_own": nearest_own, "nearest_other": other,
            "no_own_centroid": no_own, "min_gap": min(gaps) if gaps else None,
            "p5_gap": float(np.percentile(gaps, 5)) if gaps else None}


# ---- model side (torch only inside) -------------------------------------------------------------------------
def load_model(name, device):
    import torch
    from redimnet2 import load_custom
    size, ds = name.split("-", 1)
    m = load_custom(size, train_type="lm", dataset=ds).eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def embed_batch(model, clips, device, batch=32):
    """clips: list of equal-length float32 arrays -> unit-norm embeddings (numpy)."""
    import torch
    outs = []
    with torch.no_grad():
        for i in range(0, len(clips), batch):
            x = torch.from_numpy(np.stack(clips[i:i + batch])).to(device)
            e = model(x).float().cpu().numpy()
            outs.append(e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9))
    return np.concatenate(outs) if outs else np.zeros((0, 1))


def time_single(model, clip, device, n=20):
    """Single-clip latency p50/p95 in ms after warm-up, and peak allocated memory on CUDA."""
    import torch
    x = torch.from_numpy(clip[None]).to(device)
    with torch.no_grad():
        for _ in range(3):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(n):
            t = time.perf_counter(); model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            ts.append(1000 * (time.perf_counter() - t))
    mem = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else None
    return float(np.percentile(ts, 50)), float(np.percentile(ts, 95)), mem


def read_wav(path):
    import soundfile as sf
    a, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == SR, f"{path}: {sr} Hz, need 16 kHz"
    return a.mean(1)


def clip(audio, w):
    return np.ascontiguousarray(audio[w["start_ms"] * SR // 1000: w["end_ms"] * SR // 1000])


# ---- verify -------------------------------------------------------------------------------------------------
def run_verify(a):
    import torch
    os.makedirs(a.out, exist_ok=True)
    audio = read_wav(a.wav)
    total_ms = len(audio) * 1000 // SR
    truth = json.load(open(a.truth))
    solo = solo_segments(truth)
    genders = dict(kv.split("=") for kv in a.genders.split(",")) if a.genders else {}
    rows, dist = [], []
    cpu_threads = torch.get_num_threads()
    for name in a.models.split(","):
        gpu = load_model(name, "cuda") if torch.cuda.is_available() else None
        cpu = load_model(name, "cpu")
        torch.set_num_threads(8)
        for win_s in [float(x) for x in a.windows.split(",")]:
            win_ms = int(win_s * 1000)
            ws = centered_windows(solo, win_ms)
            if len(ws) < 4:
                rows.append({"model": name, "window_s": win_s, "n_windows": len(ws), "note": "too few windows"})
                continue
            clips = [clip(audio, w) for w in ws]
            labels = [w["speaker"] for w in ws]
            dev_idx = {i for i, w in enumerate(ws) if (w["start_ms"] + w["end_ms"]) / 2 < total_ms / 2}
            model, device = (gpu, "cuda") if gpu is not None else (cpu, "cpu")
            E = embed_batch(model, clips, device)
            same, diff = pair_scores(E, labels)
            auc = roc_auc(same, diff)
            e_all, thr_all = eer(same, diff)
            d_same, d_diff = pair_scores(E, labels, lambda i, j: i in dev_idx and j in dev_idx)
            v_same, v_diff = pair_scores(E, labels, lambda i, j: i not in dev_idx and j not in dev_idx)
            e_dev, thr_dev = eer(d_same, d_diff)
            far, frr = far_frr(v_same, v_diff, thr_dev) if thr_dev is not None else (None, None)
            sg = {}
            if genders:
                g = [genders.get(l) for l in labels]
                s_same, s_diff = pair_scores(E, labels, lambda i, j: g[i] is not None and g[i] == g[j])
                e_sg, _ = eer(s_same, s_diff)
                sg = {"sg_n_diff": len(s_diff), "sg_eer": e_sg, "sg_auc": roc_auc(s_same, s_diff),
                      "sg_diff_mean": float(s_diff.mean()) if len(s_diff) else None}
            gp50, gp95, gmem = time_single(gpu, clips[0], "cuda") if gpu is not None else (None, None, None)
            cp50, cp95, _ = time_single(cpu, clips[0], "cpu", n=10)
            row = {"model": name, "window_s": win_s, "n_windows": len(ws), "n_same": len(same), "n_diff": len(diff),
                   "same_mean": float(same.mean()), "same_std": float(same.std()),
                   "diff_mean": float(diff.mean()), "diff_std": float(diff.std()),
                   "auc": auc, "eer": e_all, "eer_thr": thr_all,
                   "dev_n_same": len(d_same), "dev_n_diff": len(d_diff), "dev_eer": e_dev, "dev_thr": thr_dev,
                   "eval_n_same": len(v_same), "eval_n_diff": len(v_diff), "eval_far": far, "eval_frr": frr,
                   **sg,
                   "gpu_p50_ms": gp50, "gpu_p95_ms": gp95, "gpu_rtf": gp50 / win_ms if gp50 else None,
                   "gpu_max_alloc_mb": gmem, "cpu8_p50_ms": cp50, "cpu8_p95_ms": cp95, "cpu8_rtf": cp50 / win_ms}
            rows.append(row)
            dist.append({"model": name, "window_s": win_s,
                         "same_pct": [float(x) for x in np.percentile(same, [5, 25, 50, 75, 95])],
                         "diff_pct": [float(x) for x in np.percentile(diff, [5, 25, 50, 75, 95])]})
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        del gpu, cpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        torch.set_num_threads(cpu_threads)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(a.out, "speaker_verification.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    json.dump({"solo_segments": len(solo), "solo_seconds": sum(s["end_ms"] - s["start_ms"] for s in solo) / 1000,
               "speakers": sorted({s["speaker"] for s in solo}), "total_ms": total_ms, "genders": genders,
               "distributions": dist},
              open(os.path.join(a.out, "speaker_verification_meta.json"), "w"), indent=1)


# ---- diar: D0 / D1 / D2 ----------------------------------------------------------------------------------
def merge_regions(segs, gap_ms=0):
    out = []
    for s in sorted(segs, key=lambda s: s["start_ms"]):
        if out and s["start_ms"] <= out[-1][1] + gap_ms:
            out[-1][1] = max(out[-1][1], s["end_ms"])
        else:
            out.append([s["start_ms"], s["end_ms"]])
    return out


def sliding_windows(regions, win_ms=2000, hop_ms=500, min_ms=1000):
    ws = []
    for a, b in regions:
        if b - a < win_ms:
            if b - a >= min_ms:
                ws.append((a, b))
            continue
        s = a
        while s + win_ms <= b:
            ws.append((s, s + win_ms)); s += hop_ms
        if ws[-1][1] < b and b - ws[-1][1] >= hop_ms:
            ws.append((b - win_ms, b))
    return ws


def frames_to_segments(frame_lab, step_ms):
    segs, cur = [], None
    for i, lab in enumerate(frame_lab):
        if lab is None:
            if cur: segs.append(cur); cur = None
            continue
        if cur and cur["speaker"] == lab and cur["end_ms"] == i * step_ms:
            cur["end_ms"] += step_ms
        else:
            if cur: segs.append(cur)
            cur = {"start_ms": i * step_ms, "end_ms": (i + 1) * step_ms, "speaker": lab}
    if cur: segs.append(cur)
    return segs


def windows_to_segments(ws, labels, total_ms, step_ms=100):
    """Each 100 ms frame takes the majority label of the windows covering it (D1)."""
    n = total_ms // step_ms + 1
    votes = [dict() for _ in range(n)]
    for (a, b), lab in zip(ws, labels):
        for i in range(a // step_ms, min(n, -(-b // step_ms))):
            votes[i][lab] = votes[i].get(lab, 0) + 1
    lab = [max(v, key=v.get) if v else None for v in votes]
    return frames_to_segments(lab, step_ms)


def ahc(E, thr=None, k=None):
    from scipy.cluster.hierarchy import fcluster, linkage
    Z = linkage(E, method="average", metric="cosine")
    if k is not None:
        return [f"C{int(x)}" for x in fcluster(Z, t=k, criterion="maxclust")]
    return [f"C{int(x)}" for x in fcluster(Z, t=1 - thr, criterion="distance")]


def single_speaker_accuracy(ref, hyp):
    """On frames where reference and hypothesis each have exactly one speaker: share with the mapped label right."""
    n = max([s["end_ms"] for s in ref + hyp] or [0]) // STEP_MS + 1
    R, H = _frames(ref, n), _frames(hyp, n)
    m = der_collar(ref, hyp, 0)["mapping"]
    ok = tot = 0
    for rf, hf in zip(R, H):
        if len(rf) == 1 and len(hf) == 1:
            tot += 1; ok += m.get(next(iter(hf))) == next(iter(rf))
    return (round(100 * ok / tot, 2) if tot else None), tot


def score(cond, ref, hyp, extra=None):
    d0, d25 = der_collar(ref, hyp, 0), der_collar(ref, hyp, 250)
    acc, nfr = single_speaker_accuracy(ref, hyp)
    row = {"condition": cond, "n_hyp_spk": d0["n_hyp_spk"], "der": d0["der"], "miss": d0["miss"], "fa": d0["fa"],
           "conf": d0["conf"], "der_c250": d25["der"], "conf_c250": d25["conf"], "single_spk_acc": acc,
           "single_spk_frames": nfr, **(extra or {})}
    print(json.dumps(row), flush=True)
    return row


def run_diar(a):
    import torch
    os.makedirs(a.out, exist_ok=True)
    audio = read_wav(a.wav)
    total_ms = len(audio) * 1000 // SR
    truth = json.load(open(a.truth))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.model, device)
    rows, outputs, agreement = [], {}, []
    for item in a.d0:
        name, path = item.split("=", 1)
        d0 = json.load(open(path))
        rows.append(score(f"D0:{name}", truth, d0))
        # D1: independent clustering over D0's speech regions
        regions = merge_regions(d0)
        ws = sliding_windows(regions, a.win_ms, a.hop_ms)
        if ws:
            # equal-length windows batch together; the short tail windows go one by one
            clips = [clip(audio, {"start_ms": s, "end_ms": e}) for s, e in ws]
            E = np.zeros((len(ws), 0))
            embs = [None] * len(ws)
            by_len = {}
            for i, c in enumerate(clips):
                by_len.setdefault(len(c), []).append(i)
            for L, idx in by_len.items():
                e = embed_batch(model, [clips[i] for i in idx], device)
                for i, v in zip(idx, e):
                    embs[i] = v
            E = np.stack(embs)
            k_ref = len({s["speaker"] for s in truth})
            for tag, labs in (("auto", ahc(E, thr=a.thr)), (f"k{k_ref}", ahc(E, k=k_ref))):
                hyp = windows_to_segments(ws, labs, total_ms)
                rows.append(score(f"D1:{name}:{tag}", truth, hyp, {"n_windows": len(ws), "thr": a.thr}))
                outputs[f"D1_{name}_{tag}"] = hyp
        # D2: keep D0 boundaries, embed each segment from its single-speaker parts only (audio where D0 has two
        # speakers at once is left out, so an interrupted turn is not pulled toward the interrupter), mean of
        # 2 s windows; relabel clear cases only
        emb = {}
        pieces = {}
        for i, st, en in solo_pieces(d0, a.min_ms):
            pieces.setdefault(i, []).append([st, en])
        for i, s in enumerate(d0):
            if i not in pieces:
                continue
            sw = sliding_windows(pieces[i], a.win_ms, a.hop_ms, a.min_ms)
            if not sw:
                continue
            vs = []
            for st, en in sw:
                vs.append(embed_batch(model, [clip(audio, {"start_ms": st, "end_ms": en})], device)[0])
            v = np.mean(vs, axis=0); emb[i] = v / (np.linalg.norm(v) + 1e-9)
        agree = {"name": name, "n_segments": len(d0), "not_embedded_by_label": {}}
        for i, s in enumerate(d0):
            if i not in emb:
                agree["not_embedded_by_label"][s["speaker"]] = agree["not_embedded_by_label"].get(s["speaker"], 0) + 1
        for key, loo in (("with_self", False), ("leave_one_out", True)):
            agree[key] = centroid_agreement(d0, emb, loo)
        agreement.append(agree)
        for margin in a.margins:
            hyp, changed = relabel_uncertain(d0, emb, margin=margin, min_ms=a.min_ms)
            rows.append(score(f"D2:{name}:m{margin}", truth, hyp, {"n_changed": len(changed), "n_embedded": len(emb)}))
            outputs[f"D2_{name}_m{margin}"] = hyp
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(a.out, "diarization_ab.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    json.dump(agreement, open(os.path.join(a.out, "centroid_agreement.json"), "w"), indent=1)
    for k, v in outputs.items():
        json.dump(v, open(os.path.join(a.out, f"{k}.json"), "w"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify"); v.add_argument("out"); v.add_argument("--wav", required=True); v.add_argument("--truth", required=True)
    v.add_argument("--genders", default=""); v.add_argument("--models", default=",".join(MODELS))
    v.add_argument("--windows", default=",".join(str(x) for x in WINDOWS_S))
    d = sub.add_parser("diar"); d.add_argument("out"); d.add_argument("--wav", required=True); d.add_argument("--truth", required=True)
    d.add_argument("--d0", action="append", required=True); d.add_argument("--model", default=MODELS[1])
    d.add_argument("--thr", type=float, required=True); d.add_argument("--margins", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    d.add_argument("--win-ms", type=int, default=2000); d.add_argument("--hop-ms", type=int, default=500)
    d.add_argument("--min-ms", type=int, default=1000)
    a = ap.parse_args(argv)
    (run_verify if a.cmd == "verify" else run_diar)(a)


if __name__ == "__main__":
    main()
