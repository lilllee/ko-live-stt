"""Where do extra speaker labels and missed speech of a diarization come from? (Phase 4-2 follow-up)

  envs/gateway/bin/python scripts/diar_trace.py OUT_DIR --truth T.json --words 'DIR/ES2004a.*.words.xml' \\
      --raw-dir DIR --name ami [--hyp pyannote=P.json ...] [--pair LABEL=D0.json,D1.json ...]

--raw-dir holds NAME.raw_offline.json / NAME.raw_live.json (scripts/diar_raw_probs.py: 10 ms, every speaker > 0.5)
and NAME.worker80.npy (scripts/diar_probs.py: the running worker's 80 ms rows). Writes OUT_DIR/trace.json and
overlap_stages.csv: time accounting of the misses, labels left over by the speaker mapping, overlapping speech at each
stage of the live path, D0/D1 on common frames. Frames are 10 ms, collar 0, the mapping is the one of
spk_embed_eval.der_collar. The reference and its words are used for scoring only, except `simulated_words`: that one
feeds the reference word times to the gateway's word_parts in place of ASR words and is marked as an assumption."""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.diar_score import STEP_MS  # noqa: E402
from scripts.spk_embed_eval import der_collar, frames_to_segments  # noqa: E402
from server.mvp.speakers import SpeakerTimeline  # noqa: E402
from server.mvp.word_speakers import word_parts  # noqa: E402


# ---- frames ---------------------------------------------------------------------------------------------------
def n_frames(*seglists):
    return max([s["end_ms"] for l in seglists for s in l] or [0]) // STEP_MS + 1


def activity(segs, n, names=None):
    """Boolean [frames, speakers]; the same rounding as diar_score._frames."""
    names = names or sorted({s["speaker"] for s in segs})
    M = np.zeros((n, len(names)), bool)
    for s in segs:
        M[max(0, s["start_ms"] // STEP_MS): min(n, -(-s["end_ms"] // STEP_MS)), names.index(s["speaker"])] = True
    return M, names


def aligned(ref, hyp, n=None):
    """Reference activity, hypothesis activity in the reference's columns (mapped labels only), hypothesis speakers
    per frame (all labels), reference names, mapping."""
    n = n or n_frames(ref, hyp)
    R, rn = activity(ref, n)
    H, hn = activity(hyp, n)
    mp = der_collar(ref, hyp, 0)["mapping"]
    HR = np.zeros_like(R)
    for h, r in mp.items():
        HR[:, rn.index(r)] = H[:, hn.index(h)]
    return R, HR, H.sum(1), rn, mp


def probs_to_segments(P, step_ms, thr=0.5):
    out = []
    for k in range(P.shape[1]):
        out += [{**s, "speaker": f"S{k}"} for s in frames_to_segments([k if p >= thr else None for p in P[:, k]], step_ms)]
    return sorted(out, key=lambda s: (s["start_ms"], s["speaker"]))


def read_words(paths):
    """AMI words XML -> ({speaker: [(start_ms, end_ms)]}, same for vocal sounds). Punctuation has no duration."""
    words, vocal = {}, {}
    for p in sorted(paths):
        spk = os.path.basename(p).split(".")[-3]
        for tag, attrs in re.findall(r"<(w|vocalsound)\s([^>]*)>", open(p, encoding="latin-1").read()):
            a = dict(re.findall(r'([\w:]+)="([^"]*)"', attrs))
            if a.get("punc") == "true" or "starttime" not in a or "endtime" not in a:
                continue
            s, e = round(1000 * float(a["starttime"])), round(1000 * float(a["endtime"]))
            if e > s:
                (words if tag == "w" else vocal).setdefault(spk, []).append((s, e))
    return words, vocal


def spans_to_segments(spans):
    out = []
    for spk, xs in spans.items():
        cur = None
        for s, e in sorted(xs):
            if cur and s <= cur["end_ms"]:
                cur["end_ms"] = max(cur["end_ms"], e)
            else:
                cur = {"start_ms": s, "end_ms": e, "speaker": spk}
                out.append(cur)
    return sorted(out, key=lambda s: s["start_ms"])


# ---- 1. misses ------------------------------------------------------------------------------------------------
def time_accounting(ref, hyp, words=None, vocal=None):
    """Raw frame counts. "elapsed" counts a frame once, speaker frames count every reference speaker in it. With
    words, the missed speaker frames (reference speakers whose mapped label is off, as many as the miss) are split by
    whether that speaker has a word there."""
    R, HR, nh, rn, _ = aligned(ref, hyp)
    nr = R.sum(1)
    miss = np.maximum(0, nr - nh)
    tot = int(nr.sum())
    r = {"ref_elapsed_frames": int((nr > 0).sum()), "ref_speaker_frames": tot,
         "ref_single_frames": int((nr == 1).sum()), "ref_overlap_elapsed_frames": int((nr > 1).sum()),
         "ref_overlap_speaker_frames": int(nr[nr > 1].sum()),
         "miss": int(miss.sum()), "miss_single": int(miss[nr == 1].sum()), "miss_overlap": int(miss[nr > 1].sum()),
         "miss_overlap_elapsed": int(((miss > 0) & (nr > 1)).sum()),
         "miss_overlap_all_silent": int(miss[(nr > 1) & (nh == 0)].sum()),
         "miss_overlap_some_found": int(miss[(nr > 1) & (nh > 0)].sum()),
         "fa": int(np.maximum(0, nh - nr).sum()),
         "conf": int((np.minimum(nr, nh) - (R & HR).sum(1)).sum()), "miss_pct": 100 * miss.sum() / tot}
    if words is not None:
        n = len(R)
        as_segs = lambda sp: [{"start_ms": s, "end_ms": e, "speaker": k} for k, xs in sp.items() for s, e in xs]
        W, _ = activity([s for s in as_segs(words) if s["speaker"] in rn], n, rn)
        V, _ = activity([s for s in as_segs(vocal or {}) if s["speaker"] in rn], n, rn)
        M = R & ~HR
        only_miss = nh <= (R & HR).sum(1)          # no wrong label in the frame: every missing speaker is a miss
        M = M & only_miss[:, None]
        r.update(miss_on_word=int((M & W).sum()), miss_on_vocalsound=int((M & V & ~W).sum()),
                 miss_off_word=int((M & ~W & ~V).sum()), miss_mixed_with_confusion=int(miss[~only_miss].sum()),
                 miss_single_on_word=int((M & W)[nr == 1].sum()), miss_single_off_word=int((M & ~W & ~V)[nr == 1].sum()),
                 miss_overlap_on_word=int((M & W)[nr > 1].sum()), miss_overlap_off_word=int((M & ~W & ~V)[nr > 1].sum()))
        short = np.zeros_like(R)
        for s in ref:
            if s["end_ms"] - s["start_ms"] < 1000:
                short[s["start_ms"] // STEP_MS: -(-s["end_ms"] // STEP_MS), rn.index(s["speaker"])] = True
        r.update(miss_on_word_in_segments_under_1s=int((M & W & short).sum()),
                 ref_word_frames_in_segments=int((R & W).sum()), ref_word_frames=int(W.sum()))
    return r


def single_rates(ref, hyp):
    R, HR, nh, _, _ = aligned(ref, hyp)
    one = R.sum(1) == 1
    both = one & (nh == 1)
    ok = int((both & (R & HR).any(1)).sum())
    return {"ref_single": int(one.sum()), "undetected": int((one & (nh == 0)).sum()),
            "two_or_more_labels": int((one & (nh > 1)).sum()), "both_single": int(both.sum()), "correct": ok,
            "acc_detected": 100 * ok / max(1, both.sum()), "acc_all_ref_single": 100 * ok / max(1, one.sum())}


def common_single(ref, a, b):
    """Two outputs on the frames where the reference and both outputs have exactly one speaker."""
    n = n_frames(ref, a, b)
    R, HA, na, _, _ = aligned(ref, a, n)
    _, HB, nb, _, _ = aligned(ref, b, n)
    one = R.sum(1) == 1
    c = one & (na == 1) & (nb == 1)
    oa, ob = c & (R & HA).any(1), c & (R & HB).any(1)
    t = max(1, int(c.sum()))
    return {"frames": int(c.sum()), "share_of_ref_single": 100 * c.sum() / max(1, one.sum()),
            "wrong_a": int((c & ~oa).sum()), "wrong_b": int((c & ~ob).sum()),
            "acc_a": 100 * oa.sum() / t, "acc_b": 100 * ob.sum() / t,
            "detected_by_a_only": int((one & (na > 0) & (nb == 0)).sum()),
            "detected_by_b_only": int((one & (nb > 0) & (na == 0)).sum())}


# ---- 2. labels nobody maps to ---------------------------------------------------------------------------------
def co_activity(ref, hyp):
    n = n_frames(ref, hyp)
    R, rn = activity(ref, n)
    H, hn = activity(hyp, n)
    C = H.T.astype(int) @ R.astype(int)
    return {h: {r: round(C[i, j] * STEP_MS / 1000, 2) for j, r in enumerate(rn)} for i, h in enumerate(hn)}


def extra_labels(ref, hyp, other=None):
    n = n_frames(ref, hyp, other or [])
    R, rn = activity(ref, n)
    H, hn = activity(hyp, n)
    mp = der_collar(ref, hyp, 0)["mapping"]
    sec = lambda x: round(float(x.sum()) * STEP_MS / 1000, 2)
    out = {}
    for i, h in enumerate(hn):
        if h in mp:
            continue
        a = H[:, i]
        mine = [s for s in hyp if s["speaker"] == h]
        out[h] = {"first_ms": min(s["start_ms"] for s in mine), "last_ms": max(s["end_ms"] for s in mine),
                  "active_s": sec(a), "segments": len(mine),
                  "ref_overlap_s": {r: sec(a & R[:, j]) for j, r in enumerate(rn)},
                  "with_other_labels_s": sec(a & (H.sum(1) > 1)), "ref_silence_s": sec(a & ~R.any(1)),
                  "ref_overlapped_speech_s": sec(a & (R.sum(1) > 1))}
        if other is not None:
            O, on = activity(other, n)
            om = der_collar(ref, other, 0)["mapping"]
            out[h]["other_output_same_time_s"] = {f"{o}->{om.get(o)}": sec(a & O[:, j]) for j, o in enumerate(on) if (a & O[:, j]).any()}
            out[h]["other_output_silent_s"] = sec(a & ~O.any(1))
    return out


def span_reach(tl, spk, min_ms=400):
    """Longest span of >= min_ms whose mean probability makes `spk` the speaker of a word lying on it (highest mean,
    >= 0.5: the rule of word_speakers); None when no such span exists. Needs no words."""
    P = [tl.probs[i] for i in range(max(tl.probs) + 1)]
    w = max(map(len, P))
    if spk >= w:
        return None
    A = np.array([list(p) + [0.0] * (w - len(p)) for p in P])
    hot = np.flatnonzero(A[:, spk] >= tl.threshold)
    if not len(hot):
        return None
    need, best = -(-min_ms // tl.frame_ms), None
    cs = np.concatenate([np.zeros((1, w)), A.cumsum(0)])
    for a in range(max(0, hot[0] - 50), hot[-1] + 1):
        for b in range(a + need, min(len(A), hot[-1] + 51) + 1):
            m = (cs[b] - cs[a]) / (b - a)
            if m.argmax() == spk and m[spk] >= tl.threshold and (best is None or b - a > best[1] - best[0]):
                best = (a, b)
    return best and {"longest_ms": (best[1] - best[0]) * tl.frame_ms, "from_ms": best[0] * tl.frame_ms, "to_ms": best[1] * tl.frame_ms}


def simulated_labels(tl, start_ms, end_ms, ref_words):
    """Labels word_parts gives to one utterance [start_ms, end_ms) under assumed word times: words of equal length,
    and the reference's words. Not what the ASR produced."""
    out = {}
    for d in (100, 200, 300, 400, 500, 600):
        ws = [["w", t, min(t + d, end_ms - start_ms)] for t in range(0, end_ms - start_ms, d)]
        out[f"equal_{d}ms"] = word_parts(ws, start_ms, end_ms, tl)
    ws = sorted((s, e) for xs in ref_words.values() for s, e in xs if s >= start_ms and e <= end_ms)
    out["reference_words"] = word_parts([["w", s - start_ms, e - start_ms] for s, e in ws], start_ms, end_ms, tl)
    return {k: [[p["speaker"], p["start_ms"], p["end_ms"]] for p in v] for k, v in out.items()}


# ---- 3. overlapping speech --------------------------------------------------------------------------------------
def overlap_metrics(ref, hyp):
    R, HR, nh, _, _ = aligned(ref, hyp)
    nr = R.sum(1)
    ro, ho = nr > 1, nh > 1
    sec = lambda x: round(float(x.sum()) * STEP_MS / 1000, 2)
    both = ro & ho
    d = der_collar(ref, hyp, 0)
    return {"ref_overlap_s": sec(ro), "hyp_overlap_s": sec(ho), "both_overlap_s": sec(both),
            "precision": 100 * both.sum() / ho.sum() if ho.any() else None,
            "recall": 100 * both.sum() / ro.sum() if ro.any() else None,
            "two_right_s": sec(ro & ((R & HR).sum(1) >= 2)), "false_overlap_single_s": sec(ho & (nr == 1)),
            "false_overlap_silence_s": sec(ho & (nr == 0)),
            **{k: d[k] for k in ("der", "miss", "fa", "conf", "n_hyp_spk")}}


def missed_overlap_elsewhere(ref, hyp, other):
    """Reference overlap where hyp has fewer than two speakers: what another system has there."""
    n = n_frames(ref, hyp, other)
    R, _, nh, _, _ = aligned(ref, hyp, n)
    _, HO, no, _, _ = aligned(ref, other, n)
    m = (R.sum(1) > 1) & (nh < 2)
    return {"frames": int(m.sum()), "other_two_or_more": int((m & (no > 1)).sum()),
            "other_two_right": int((m & ((R & HO).sum(1) >= 2)).sum())}


def missing_speaker_probs(ref, hyp, P):
    """10 ms probabilities of the reference speakers hyp leaves out while it has exactly one, right, speaker."""
    n = min(n_frames(ref, hyp), len(P))
    R, HR, nh, rn, mp = aligned(ref, hyp, n)
    inv = {r: int(h[1:]) for h, r in mp.items()}
    f = (R.sum(1) == 2) & (nh == 1) & ((R & HR).sum(1) == 1)
    v = np.concatenate([P[:n][f & R[:, j] & ~HR[:, j], inv[r]] for j, r in enumerate(rn) if r in inv])
    return {"frames": int(len(v)), "median": float(np.median(v)), "share_ge_0.25": float((v >= .25).mean()),
            "share_lt_0.05": float((v < .05).mean())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--truth", required=True)
    ap.add_argument("--words", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--hyp", action="append", default=[])
    ap.add_argument("--pair", action="append", default=[])
    a = ap.parse_args(argv)
    load = lambda p: json.load(open(p))
    ref = load(a.truth)
    words, vocal = read_words(glob.glob(a.words))
    f = lambda s: os.path.join(a.raw_dir, f"{a.name}.{s}")
    off, live = load(f("raw_offline.json")), load(f("raw_live.json"))
    W80 = np.load(f("worker80.npy"))
    tl = SpeakerTimeline()
    tl.add(0, W80.tolist())
    top = [None if s is None else f"S{s}" for s in (tl.frames[i] for i in range(len(W80)))]
    stages = {"offline_raw_10ms": off, "live_raw_10ms": live, "live_worker_80ms": probs_to_segments(W80, 80),
              "live_timeline_top1": frames_to_segments(top, 80)}
    others = {k: load(p) for k, p in (h.split("=", 1) for h in a.hyp)}
    word_refs = {"segments": ref, "words": spans_to_segments(words)}

    T = {"accounting": {}, "single": {}, "extra": {}, "matrix": {}, "der": {}}
    for k, h in {**stages, **others}.items():
        T["accounting"][k] = time_accounting(ref, h, words, vocal)
        T["single"][k] = single_rates(ref, h)
        T["matrix"][k] = {"co_active_s": co_activity(ref, h), "mapping": der_collar(ref, h, 0)["mapping"]}
        T["extra"][k] = extra_labels(ref, h, off)
        T["der"][k] = {f"collar{c}": der_collar(ref, h, c) for c in (0, 250)}
    rows = [{"reference": rn, "stage": k, **overlap_metrics(r, h)} for rn, r in word_refs.items()
            for k, h in {**stages, **others}.items()]
    T["overlap"] = rows
    T["missed_overlap_elsewhere"] = {f"{rn}:{k}": missed_overlap_elsewhere(r, live, h) for rn, r in word_refs.items()
                                     for k, h in others.items()}
    T["missing_speaker_probs"] = {f"{rn}:{m}": missing_speaker_probs(r, s, np.load(f(f"raw_{m}.npy")))
                                  for rn, r in word_refs.items() for m, s in (("offline", off), ("live", live))}
    T["extra_label_to_display"] = {}
    for h, e in T["extra"]["live_worker_80ms"].items():
        k = int(h[1:])
        s0 = min((s["start_ms"] for s in ref if s["end_ms"] > e["first_ms"]), default=e["first_ms"])
        s1 = max(s["end_ms"] for s in ref if s["start_ms"] < e["last_ms"] + 1000)
        T["extra_label_to_display"][h] = {"display_label": f"S{k + 1}", "span_reach": span_reach(tl, k),
                                          "assumed_utterance_ms": [s0, s1],
                                          "simulated_words": simulated_labels(tl, s0, s1, words)}
    T["common_single"] = {k: common_single(ref, *map(load, v.split(","))) for k, v in (p.split("=", 1) for p in a.pair)}
    os.makedirs(a.out, exist_ok=True)
    json.dump(T, open(os.path.join(a.out, "trace.json"), "w"), indent=1)
    with open(os.path.join(a.out, "overlap_stages.csv"), "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    print(json.dumps({"out": a.out, "stages": list(T["der"])}))


if __name__ == "__main__":
    main()
