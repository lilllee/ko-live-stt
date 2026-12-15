"""Phase-3 task 4, one re-comparison: Cohere token confidence of the separated-output candidate groups (GPU; run with
envs/cohere, loads its own copy of the model, ~5 GB).

  envs/cohere/bin/python scripts/sep_conf.py OUT_DIR [--sep results/sep_poc]
                                                     [--features results/phase3/sep_select/features.csv]

Every separated track (window x s1 / s2) that produced a candidate group in FEATURES (scripts/sep_select.py) is scored
by the offline Cohere copy with the settings of sep_poc.py transcribe (language ko, verbatim, max_new_tokens 448):
  teacher-forced  the stored window text (asr.jsonl, where the group's words come from) in one forward pass: the
                  log-probability of each of its tokens (the processor's training tokenisation) and of <|endoftext|>
                  (where the engine collapsed a repeat loop the stored text is the collapsed one, scored as it is);
                  words = whitespace tokens, each character owned by the token whose prefix decode first reaches it
                  (cohere_probe.word_logprobs)
  free            the track decoded again with scores: whether it gives the stored text exactly (after collapse_repeats,
                  as the engine), whether collapse_repeats changed it, whether its tokens are the teacher-forced ones,
                  and the largest word log-prob difference to the teacher-forced scores where they are
Group features (teacher-forced, the group's words located as sep_score.timed_tokens does):
  conf_mean   mean over its words of the word's mean token log-prob
  conf_min    lowest token log-prob in its words
  conf_track  mean word log-prob of the whole track
A log-probability is not an accuracy.
Writes OUT_DIR/conf.csv (gen, id, features: sep_select.py --extra-features), tracks.csv (per track, no text) and
conf.json (counts, times).
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engines.base import collapse_repeats  # noqa: E402
from scripts.cohere_probe import Probe, generated_logprobs, model_revision, word_logprobs  # noqa: E402
from scripts.sep_score import flat  # noqa: E402

CONF = ["conf_mean", "conf_min", "conf_track"]


@torch.inference_mode()
def teacher_forced(p, audio, inp, text):
    """[(token id, log-prob)] of the stored text and <|endoftext|> given the audio, and whether the processor's prompt
    is the one generate gets."""
    prompt = p.proc.apply_transcription_request([audio], language="ko", transcript_mode="verbatim", tokenize=False)[0]
    tf = p.proc(audio=[audio], text=[prompt + text + "<|endoftext|>"], output_labels=True, return_tensors="pt")
    dec, labels = tf["decoder_input_ids"], tf["labels"][0]
    n = inp["decoder_input_ids"].shape[1]
    same_prompt = bool(torch.equal(dec[:, :n].cpu(), inp["decoder_input_ids"].cpu()))
    logits = p.model(input_features=inp["input_features"], attention_mask=inp["attention_mask"],
                     decoder_input_ids=dec.to(p.model.device)).logits[0].float()
    lp = torch.log_softmax(logits, -1)
    keep = (labels != -100).nonzero()[:, 0]
    toks = labels[keep]
    vals = lp[keep.to(lp.device), toks.to(lp.device)]
    return list(zip(toks.tolist(), vals.tolist())), same_prompt


def group_words(text, k, n_words) -> list:
    """Indices into text.split() of a group's words: k / n_words count only tokens with characters left after
    normalisation (sep_score.timed_tokens)."""
    keep = [i for i, t in enumerate(text.split()) if flat(t)]
    return keep[k:k + n_words]


def score_track(p, audio, stored):
    inp, idx = p.inputs([audio])
    t = time.perf_counter()
    o, _ = p.gen(inp, output_scores=True, return_alignment_logits=True)
    (row_free,), _ = generated_logprobs(p, o, inp["decoder_input_ids"].shape[1])
    raw = " ".join(p.texts(o.sequences, idx)).strip()
    free = collapse_repeats(raw)
    row_tf, same_prompt = teacher_forced(p, audio, inp, stored)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    words, _ = word_logprobs(p, row_tf)
    rec = {"free_match": free == stored, "collapsed": free != raw, "same_prompt": same_prompt,
           "words_aligned": [w for w, _, _ in words] == stored.split(),
           "same_tokens": [t for t, _ in row_free] == [t for t, _ in row_tf], "max_word_diff": None,
           "tokens": len(row_tf), "s": round(dt, 4)}
    if rec["same_tokens"]:
        wf, _ = word_logprobs(p, row_free)
        rec["max_word_diff"] = round(max((abs(a[1] - b[1]) for a, b in zip(wf, words)), default=0.0), 4)
    return rec, words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sep", default=os.path.join(ROOT, "results", "sep_poc"))
    ap.add_argument("--features", default=os.path.join(ROOT, "results", "phase3", "sep_select", "features.csv"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.features, encoding="utf-8") as f:
        groups = list(csv.DictReader(f))
    asr = {}
    with open(os.path.join(a.sep, "asr.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            asr[r["id"]] = r
    tracks = sorted({tuple(g["id"].rsplit(":", 2)[:2]) for g in groups})
    t_all = time.perf_counter()
    p = Probe()
    t_load = time.perf_counter() - t_all
    words, trows = {}, []
    for jid, src in tracks:
        z = np.load(os.path.join(a.sep, "sep", jid + ".npz"))
        audio = np.asarray(z["out"][0 if src == "s1" else 1], np.float32)
        rec, ws = score_track(p, audio, asr[jid][src]["text"])
        words[(jid, src)] = ws
        trows.append({"job": jid, "src": src, **rec})
    gpu_s = time.perf_counter() - t_all
    rows, unmapped = [], 0
    for g in groups:
        jid, src, k = g["id"].rsplit(":", 2)
        text, ws = asr[jid][src]["text"], words[(jid, src)]
        ix = group_words(text, int(k), int(g["n_words"]))
        assert " ".join(text.split()[i] for i in ix) == g["text"], g["id"]
        if len(ws) != len(text.split()):
            unmapped += 1
            continue
        rows.append({"gen": g["gen"], "id": g["id"],
                     "conf_mean": round(float(np.mean([ws[i][1] for i in ix])), 4),
                     "conf_min": round(float(min(ws[i][2] for i in ix)), 4),
                     "conf_track": round(float(np.mean([w[1] for w in ws])), 4)})
    rep = {"model_revision": model_revision(), "groups": len(groups), "groups_scored": len(rows),
           "groups_unmapped": unmapped, "tracks": len(trows),
           **{k: sum(r[k] for r in trows) for k in ("free_match", "collapsed", "same_prompt", "words_aligned",
                                                       "same_tokens")},
           "max_word_diff_same_tokens": max((r["max_word_diff"] for r in trows if r["max_word_diff"] is not None),
                                            default=None),
           "load_s": round(t_load, 1), "gpu_wall_s": round(gpu_s, 1),
           "track_s": round(sum(r["s"] for r in trows), 1),
           "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    with open(os.path.join(a.out, "conf.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["gen", "id"] + CONF)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "tracks.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(trows[0]))
        w.writeheader()
        w.writerows(trows)
    with open(os.path.join(a.out, "conf.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
