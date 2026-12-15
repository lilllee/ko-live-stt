"""Score the live speaker labels of a stored session against an offline reference.

  envs/gateway/bin/python scripts/diar_eval.py <session_id> <ref.json> [--out results/mvp_eval/<name>.json]

ref.json: [{"start_ms", "end_ms", "speaker"}] in the session's stream time (scripts/diar_offline_ref.py writes it).
Metrics:
  label_accuracy     share of utterances whose label equals the reference majority speaker of its span, under the
                     best one-to-one mapping of live labels to reference speakers (best_map: exact up to 8, else greedy)
  mixed_utterances   utterances still holding >= 2 reference speakers with >= 400 ms each (a missed split)
  label_delay_ms     p50/p95 of delay_ms of the speaker/revise events
  speech_end_to_final_ms   p50/p95 over finals that were not catch-up
der() (scripts/meeting_eval.py): DER-style missed / false alarm / confusion over time against a reference with
overlapped speech, a collar, and the share of reference speech labelled 미확인 (speaker None)."""
import argparse
import collections
import itertools
import json
import os
import sys

MIX_MS = 400
COLLAR_MS = 250           # not scored: this long before and after every reference row boundary (NIST md-eval style)
STEP_MS = 10


def overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def per_speaker(u, ref):
    out = {}
    for r in ref:
        o = overlap(u["start_ms"], u["end_ms"], r["start_ms"], r["end_ms"])
        if o:
            out[r["speaker"]] = out.get(r["speaker"], 0) + o
    return out


def evaluate(utts, ref):
    rows = []
    for u in utts:
        sp = per_speaker(u, ref)
        major = max(sp, key=sp.get) if sp else None
        rows.append((u.get("speaker"), major, sum(1 for v in sp.values() if v >= MIX_MS) >= 2))
    scored = [(p, r) for p, r, _ in rows if r is not None]
    hits = collections.Counter((p, r) for p, r in scored if p)
    m = best_map(hits, sorted({p for p, _ in hits}), sorted({r for _, r in scored}))
    best = sum(hits[pr] for pr in m.items())
    return {"n_utterances": len(utts), "n_scored": len(scored),
            "label_accuracy": round(best / len(scored), 3) if scored else None,
            "unlabelled": sum(1 for p, _ in scored if not p),
            "mixed_utterances": sum(1 for *_, mixed in rows if mixed)}


def best_map(score, hs, rs) -> dict:
    """One-to-one mapping {h: r} of labels hs to speakers rs maximising the summed score[(h, r)] (missing = 0); pairs
    scoring <= 0 stay unmapped. Every assignment is tried when both sides have <= 8 entries, else greedy by score."""
    def s(h, r):
        return score.get((h, r), 0)
    if max(len(hs), len(rs)) > 8:
        out, used = {}, set()
        for (h, r), v in sorted(score.items(), key=lambda kv: -kv[1]):
            if v > 0 and h not in out and r not in used:
                out[h] = r
                used.add(r)
        return out
    if len(hs) <= len(rs):
        pairs = (list(zip(hs, p)) for p in itertools.permutations(rs, len(hs)))
    else:
        pairs = (list(zip(p, rs)) for p in itertools.permutations(hs, len(rs)))
    best = max(pairs, key=lambda ps: sum(max(0, s(h, r)) for h, r in ps), default=[])
    return {h: r for h, r in best if s(h, r) > 0}


def merge_turns(rows) -> list:
    """Back-to-back or overlapping rows of one speaker as one turn, so no collar is cut where nobody changes."""
    out = []
    for r in sorted(rows, key=lambda r: (r["speaker"], r["start_ms"])):
        if out and out[-1]["speaker"] == r["speaker"] and r["start_ms"] <= out[-1]["end_ms"]:
            out[-1]["end_ms"] = max(out[-1]["end_ms"], r["end_ms"])
        else:
            out.append({"start_ms": r["start_ms"], "end_ms": r["end_ms"], "speaker": r["speaker"]})
    return out


def der(hyp, ref, collar_ms=COLLAR_MS, step_ms=STEP_MS) -> dict:
    """hyp / ref: [{"start_ms", "end_ms", "speaker"}]; overlapping reference rows are overlapped speech, a hypothesis
    speaker None is 미확인 (never mapped). Reference rows go through merge_turns first. On step_ms frames outside the
    collar (reference timing noise of +-0.5 s still inflates the errors), with labels mapped to speakers by most
    shared time (best_map): missed = reference speakers beyond hypothesis ones, false alarm = the reverse, confusion =
    the rest that is not a mapped match; der_pct = their sum / reference speaker time. `overlap` repeats them for frames
    with >= 2 reference speakers; unknown_label_pct = reference speech time that a 미확인 hypothesis covers."""
    import numpy as np
    ref = merge_turns(ref)
    n = -(-max([r["end_ms"] for r in ref + hyp] + [0]) // step_ms)

    def mask(rows):
        m = np.zeros(n, bool)
        for r in rows:
            m[r["start_ms"] // step_ms:max(r["start_ms"], r["end_ms"]) // step_ms] = True
        return m
    rs = sorted({r["speaker"] for r in ref})
    hs = sorted({h["speaker"] for h in hyp if h.get("speaker")})
    R = {r: mask([x for x in ref if x["speaker"] == r]) for r in rs}
    H = {h: mask([x for x in hyp if x.get("speaker") == h]) for h in hs}
    unknown = mask([x for x in hyp if not x.get("speaker")])
    scored = np.ones(n, bool)
    c = collar_ms // step_ms
    for x in ref:
        for b in (x["start_ms"] // step_ms, x["end_ms"] // step_ms):
            scored[max(0, b - c):b + c] = False
    nref = sum((m.astype(int) for m in R.values()), np.zeros(n, int))
    nhyp = sum((m.astype(int) for m in H.values()), unknown.astype(int))
    mapping = best_map({(h, r): int((H[h] & R[r] & scored).sum()) for h in hs for r in rs}, hs, rs)
    correct = sum(((H[h] & R[r]).astype(int) for h, r in mapping.items()), np.zeros(n, int))

    def sec(frames):
        return round(float(frames) * step_ms / 1000, 2)

    def parts(sel):
        nr, nh = nref[sel], nhyp[sel]
        return {"ref_speech_s": sec(nr.sum()), "missed_s": sec(np.maximum(nr - nh, 0).sum()),
                "false_alarm_s": sec(np.maximum(nh - nr, 0).sum()),
                "confusion_s": sec((np.minimum(nr, nh) - correct[sel]).sum())}
    over, speech = scored & (nref >= 2), scored & (nref >= 1)
    tot = parts(scored)
    err = tot["missed_s"] + tot["false_alarm_s"] + tot["confusion_s"]
    return {"collar_ms": collar_ms, "scored_s": sec(scored.sum()), **tot,
            "der_pct": round(100.0 * err / tot["ref_speech_s"], 2) if tot["ref_speech_s"] else None,
            "mapping": mapping, "overlap": {"region_s": sec(over.sum()), **parts(over)},
            "unknown_label_pct": round(100.0 * float((unknown & speech).sum()) / float(speech.sum()), 2)
            if speech.any() else None}


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(q * len(s)))], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("ref")
    ap.add_argument("--out")
    ap.add_argument("--sessions-dir", default=os.environ.get("STT_SESSIONS_DIR", "results/sessions"))
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from server.mvp.store import SessionStore
    st = SessionStore(a.sessions_dir)
    utts = [u for u in st.utterances(a.session) if u.get("source") != "sys"]
    ref = json.load(open(a.ref))
    r = evaluate(utts, ref)
    delays = [e.get("delay_ms") for k in ("speaker", "revise") for e in st.events(a.session, k)]
    finals = st.events(a.session, "final")
    e2f = [f["speech_end_to_final_ms"] for f in finals if f.get("speech_end_to_final_ms") is not None and not f.get("catchup")]
    r.update({"session": a.session, "ref": a.ref,
              "label_delay_ms": {"p50": pct([d for d in delays if d is not None], 0.5),
                                 "p95": pct([d for d in delays if d is not None], 0.95)},
              "speech_end_to_final_ms": {"p50": pct(e2f, 0.5), "p95": pct(e2f, 0.95)}})
    print(json.dumps(r, ensure_ascii=False, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(r, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
