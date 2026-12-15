"""Build a real-speech evaluation set from iPhone recordings of a read script.

Each saved utterance (results/recordings/<tag>_u<n>.wav, RAW 16 kHz) is transcribed by anchor models through the gateway.
An utterance is assigned to the script line it matches best (1 - CER, no spaces). Consecutive utterances that together
match a line better (the VAD split one sentence) are merged. Utterances that match no line (sim < MIN_SIM) are listed as
unmatched: chatter, retries or audio both anchors failed on. That last case biases the set slightly in favour of the
anchors, so the unmatched count is always reported.

usage: build_real_eval.py <script.txt> <out.jsonl> <tag> [<tag> ...]
       tag = recording prefix, e.g. 20261210_221247_qwen_ko
"""
import glob
import json
import os
import re
import sys
import urllib.request

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.textnorm import score  # noqa: E402

ANCHORS = ["qwen_ko", "cohere"]
MIN_SIM = 0.45


def tx(model, x):
    req = urllib.request.Request(f"http://127.0.0.1:8003/api/transcribe?model={model}&gate=0",
                                 data=(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes(), method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=300).read()).get("text", "")


def sim(ref, hyp):
    e, n = score(ref, hyp)["norm_nospace"]
    return 1.0 - e / max(n, 1)


def main():
    script, out, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
    lines = [l.strip() for l in open(script, encoding="utf-8") if l.strip()]
    utts = []
    for tag in tags:
        fs = glob.glob(os.path.join(ROOT, "results", "recordings", f"{tag}_u*.wav"))
        fs.sort(key=lambda f: int(re.search(r"_u(\d+)\.wav$", f).group(1)))
        for f in fs:
            x, _ = sf.read(f, dtype="float32")
            hyps = {m: tx(m, x) for m in ANCHORS}
            utts.append({"file": os.path.relpath(f, ROOT), "dur": round(len(x) / 16000, 2), "hyps": hyps})
            print(f"  {os.path.basename(f)} {len(x) / 16000:.1f}s  " + " | ".join(f"{m}: {h}" for m, h in hyps.items()), flush=True)

    def best_line(hyps):
        cands = [(max(sim(l, h) for h in hyps.values()), i) for i, l in enumerate(lines)]
        return max(cands)

    items, cur, unmatched = [], None, []
    for u in utts:
        s, li = best_line(u["hyps"])
        if cur is not None:
            merged = {m: (cur["hyps"][m] + " " + u["hyps"][m]).strip() for m in ANCHORS}
            s_cur = max(sim(lines[cur["line"]], h) for h in cur["hyps"].values())
            s_merged = max(sim(lines[cur["line"]], h) for h in merged.values())
            if s_merged > s_cur + 0.05:
                cur["files"].append(u["file"]); cur["hyps"] = merged; cur["sim"] = round(s_merged, 3)
                continue
        if s >= MIN_SIM:
            cur = {"line": li, "ref": lines[li], "files": [u["file"]], "hyps": dict(u["hyps"]), "sim": round(s, 3)}
            items.append(cur)
        else:
            unmatched.append(u); cur = None

    with open(out, "w", encoding="utf-8") as fo:
        for it in items:
            fo.write(json.dumps({k: it[k] for k in ("line", "ref", "files", "sim")}, ensure_ascii=False) + "\n")
    covered = sorted({it["line"] for it in items})
    print(f"\nutterances {len(utts)} | items {len(items)} | script lines covered {len(covered)}/{len(lines)} | unmatched {len(unmatched)}")
    print("missing lines:", [i + 1 for i in range(len(lines)) if i not in covered])
    for u in unmatched:
        print("  unmatched:", os.path.basename(u["file"]), u["dur"], u["hyps"])


if __name__ == "__main__":
    main()
