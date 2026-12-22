"""Were the frames a diarization missed audible, and how close was the model? (Phase 4-2 follow-up)

  envs/analysis/bin/python scripts/diar_miss_probe.py OUT.json --wav W --truth T.json --words GLOB --raw-dir DIR --name ami

Reference single-speaker frames (10 ms): level of the mix (100 ms RMS) and the model's probability of the right
speaker, for detected and missed frames with and without a reference word; length of the missed runs. The level shows
only whether there is sound, not whose. Words are the corpus' forced alignment, which can stretch over short pauses."""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.diar_trace import activity, aligned, n_frames, read_words  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    for k in ("--wav", "--truth", "--words", "--raw-dir", "--name"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    import soundfile as sf
    x, sr = sf.read(a.wav)
    ref = json.load(open(a.truth))
    words, _ = read_words(glob.glob(a.words))
    res = {}
    gaps = np.concatenate([np.array([q[0] - p[1] for p, q in zip(w, w[1:])]) for w in map(sorted, words.values())])
    res["word_gaps_ms"] = {"zero": int((gaps <= 0).sum()), "1_300": int(((gaps > 0) & (gaps <= 300)).sum()), "over_300": int((gaps > 300).sum())}
    h = sr // 100
    e = np.add.reduceat(x ** 2, np.arange(0, len(x) // h * h, h)) / h
    db = 10 * np.log10(np.convolve(e, np.ones(10) / 10, "same") + 1e-12)
    for mode in ("offline", "live"):
        hyp = json.load(open(f"{a.raw_dir}/{a.name}.raw_{mode}.json"))
        P = np.load(f"{a.raw_dir}/{a.name}.raw_{mode}.npy")
        n = min(n_frames(ref, hyp), len(P), len(db))
        R, _, nh, rn, mp = aligned(ref, hyp, n)
        W = activity([{"start_ms": s, "end_ms": t, "speaker": k} for k, v in words.items() for s, t in v], n, rn)[0]
        col = {r: int(k[1:]) for k, r in mp.items()}
        one = R.sum(1) == 1
        who = R.argmax(1)
        p = P[np.arange(n), np.array([col[r] for r in rn])[who]]
        onw = W[np.arange(n), who]
        quiet = float(np.percentile(db[:n][~R.any(1)], 50))
        det = float(np.percentile(db[:n][one & (nh > 0)], 10))
        miss = one & (nh == 0)
        r = {"level_outside_reference_p50_db": quiet, "level_detected_p10_db": det}
        for k, m in (("detected", one & (nh > 0)), ("missed_on_word", miss & onw), ("missed_off_word", miss & ~onw)):
            r[k] = {"s": round(m.sum() / 100, 2), "level_p10_50_90_db": [round(float(v), 1) for v in np.percentile(db[:n][m], [10, 50, 90])],
                    "share_below_detected_p10": float((db[:n][m] < det).mean()),
                    "prob_median": float(np.median(p[m])), "prob_ge_0.25": float((p[m] >= .25).mean()), "prob_lt_0.05": float((p[m] < .05).mean())}
        ed = np.flatnonzero(np.diff(np.concatenate([[0], miss.astype(int), [0]])))
        L = (ed[1::2] - ed[::2]) * 10
        r["missed_runs_s"] = {k: round(float(L[(L > lo) & (L <= hi)].sum()) / 1000, 2) for k, lo, hi in
                              (("le_250ms", 0, 250), ("250_500ms", 250, 500), ("500_1000ms", 500, 1000), ("over_1s", 1000, 10**9))}
        r["last_active_s"] = {f"S{k}": round(float(np.flatnonzero(P[:n, k] > .5)[-1]) / 100, 2) for k in range(8) if (P[:n, k] > .5).any()}
        res[mode] = r
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
