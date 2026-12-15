"""Score diarization output against a reference, and label transcript utterances with a diarization result.

  envs/gateway/bin/python scripts/diar_score.py REF.json HYP.json [HYP2.json ...]
  envs/gateway/bin/python scripts/diar_score.py --session SESSION_DIR HYP.json [HYP2.json ...]
  envs/gateway/bin/python scripts/diar_score.py --subs SUBS.vtt FROM_S TO_S HYP.json [HYP2.json ...]
  envs/gateway/bin/python scripts/diar_score.py --session-segs SESSION_ID OUT.json   (live labels of a stored meeting)

Segments are [{"start_ms", "end_ms", "speaker"}] (scripts/diar_candidates.py, scripts/diar_pyannote.py and the
*.truth.json files use this shape). DER is frame based (10 ms), collar 0, overlap scored, under the best one-to-one
mapping of hypothesis to reference speakers. --session prints each final utterance of a stored meeting with the
majority speaker of its span in every hypothesis (for recordings without a reference). --subs checks against
human subtitles, which mark two people talking within one cue with "- " lines (see turn_check)."""
import itertools
import json
import os
import sys

STEP_MS = 10


def _frames(segs, n):
    out = [set() for _ in range(n)]
    for s in segs:
        for i in range(max(0, s["start_ms"] // STEP_MS), min(n, -(-s["end_ms"] // STEP_MS))):
            out[i].add(s["speaker"])
    return out


def der(ref, hyp):
    n = max([s["end_ms"] for s in ref + hyp] or [0]) // STEP_MS + 1
    R, H = _frames(ref, n), _frames(hyp, n)
    rs = sorted({s["speaker"] for s in ref})
    hs = sorted({s["speaker"] for s in hyp})
    co = {(h, r): 0 for h in hs for r in rs}
    for rf, hf in zip(R, H):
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
    for rf, hf in zip(R, H):
        nr, nh = len(rf), len(hf)
        correct = sum(1 for h in hf if best_map.get(h) in rf)
        total += nr
        miss += max(0, nr - nh)
        fa += max(0, nh - nr)
        conf += min(nr, nh) - correct
    pct = (lambda x: round(100.0 * x / total, 2)) if total else (lambda x: 0.0)
    return {"der": pct(miss + fa + conf), "miss": pct(miss), "fa": pct(fa), "conf": pct(conf),
            "n_ref_spk": len(rs), "n_hyp_spk": len(hs), "mapping": best_map}


def utterance_labels(utts, hyp):
    out = []
    for u in utts:
        acc = {}
        for s in hyp:
            o = min(u["end_ms"], s["end_ms"]) - max(u["start_ms"], s["start_ms"])
            if o > 0:
                acc[s["speaker"]] = acc.get(s["speaker"], 0) + o
        out.append(max(acc, key=acc.get) if acc else "-")
    return out


def cues_from_subs(path, from_s, to_s):
    """Subtitle cues starting in [from_s, to_s), times relative to from_s. A cue whose lines start with "-" and that
    holds two or more of them is a dialogue cue: human subtitlers mark two people talking within one cue this way."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from sub_cer import parse_subs
    out = []
    for c in parse_subs(open(path, encoding="utf-8").read(), from_s, to_s):
        t = c["text"].strip()
        out.append({"start_ms": round((c["start_s"] - from_s) * 1000), "end_ms": round((c["end_s"] - from_s) * 1000),
                    "dialogue": t.startswith("-") and " - " in t})
    return out


def turn_check(cues, hyp, min_ms=160):
    """Label-free check against subtitles: share of dialogue cues in which the hypothesis has >= 2 speakers with
    >= min_ms each (higher is better), and the same share for the other cues (mostly one person; lower is better)."""
    def split(c):
        acc = {}
        for s in hyp:
            o = min(c["end_ms"], s["end_ms"]) - max(c["start_ms"], s["start_ms"])
            if o > 0:
                acc[s["speaker"]] = acc.get(s["speaker"], 0) + o
        return sum(1 for v in acc.values() if v >= min_ms) >= 2
    d = [split(c) for c in cues if c["dialogue"]]
    o = [split(c) for c in cues if not c["dialogue"]]
    pct = lambda xs: round(100.0 * sum(xs) / len(xs), 1) if xs else 0.0
    return {"dialogue_cues": len(d), "dialogue_split": pct(d), "single_cues": len(o), "single_split": pct(o)}


def segments_from_utterances(utts):
    """Stored meeting utterances (server.mvp.store.SessionStore.utterances) -> speaker segments; unlabelled ones dropped."""
    return [{"start_ms": u["start_ms"], "end_ms": u["end_ms"], "speaker": u["speaker"]} for u in utts if u.get("speaker")]


def _load(p):
    return json.load(open(p))


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    if argv[0] == "--session":
        sdir, hyps = argv[1], argv[2:]
        utts = [json.loads(l) for l in open(os.path.join(sdir, "transcript.jsonl"))]
        utts = [u for u in utts if u.get("type") == "final"]
        names = [os.path.basename(h).rsplit(".json", 1)[0] for h in hyps]
        labels = [utterance_labels(utts, _load(h)) for h in hyps]
        for h, nm in zip(hyps, names):
            segs = _load(h)
            spk = {}
            for s in segs:
                spk[s["speaker"]] = spk.get(s["speaker"], 0) + s["end_ms"] - s["start_ms"]
            print(f"# {nm}: {len(spk)} speakers, talk time " +
                  ", ".join(f"{k} {v / 1000:.1f}s" for k, v in sorted(spk.items())))
        print("time | " + " | ".join(names) + " | text")
        for i, u in enumerate(utts):
            print(f"{u['start_ms'] / 1000:5.1f}-{u['end_ms'] / 1000:5.1f} | " +
                  " | ".join(l[i] for l in labels) + f" | {u['text']}")
        return
    if argv[0] == "--session-segs":
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, root)
        from server.mvp.store import SessionStore
        segs = segments_from_utterances(SessionStore(os.path.join(root, "results", "sessions")).utterances(argv[1]))
        json.dump(segs, open(argv[2], "w"), indent=1)
        print(json.dumps({"session": argv[1], "segments": len(segs), "speakers": len({x["speaker"] for x in segs})}))
        return
    if argv[0] == "--subs":
        cues = cues_from_subs(argv[1], float(argv[2]), float(argv[3]))
        for h in argv[4:]:
            segs = _load(h)
            r = turn_check(cues, segs)
            r.update(hyp=h, n_hyp_spk=len({x["speaker"] for x in segs}))
            print(json.dumps(r, ensure_ascii=False))
        return
    ref = _load(argv[0])
    for h in argv[1:]:
        r = der(ref, _load(h))
        r["hyp"] = h
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
