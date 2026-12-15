"""Phase-3 task 5: do vocabulary hints help Qwen-KO on a real meeting? Three conditions on the same audio: no hint,
the real term list prepared from the agenda before the meeting, and a wrong list (terms nobody says).

  envs/gateway/bin/python scripts/term_hint_eval.py --wav MEETING.wav --ref TRANSCRIPT.tsv --terms TERMS.tsv
                                                    --wrong WRONG_TERMS.tsv OUT_DIR [--model qwen_ko]
Term files: one term per line, or term<TAB>kind (read_terms; only the term is used here).

Each transcript row (a turn; rows closer than 0.3 s are joined up to 15 s) is cut from the recording and sent to the
worker's POST /transcribe with ?terms= (server/worker.py; Qwen-KO puts them in its system message, engines/qwen.py).
Per condition: CER of all turns, term recall (term_stats with the real list), and terms written where nobody said them
(with the real list, and with the wrong list). The worker is shared: run it outside load tests. Audio stays local.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.textnorm import normalize  # noqa: E402

SR = 16000


def _flat(text):
    return normalize(text).replace(" ", "")


def term_stats(terms, pairs) -> dict:
    """terms: the hint list; pairs: [(reference text, hypothesis text)] per stretch (window / turn). Matching ignores
    spacing and punctuation. recalled = per stretch min(reference count, hypothesis count) of each term;
    unspoken_inserted = hypothesis occurrences beyond what the reference has in that stretch."""
    out = {"terms": len(terms), "ref_occurrences": 0, "recalled": 0, "unspoken_inserted": 0, "per_term": {}}
    keys = [(t, _flat(t)) for t in terms if _flat(t)]
    for ref, hyp in pairs:
        r, h = _flat(ref), _flat(hyp)
        for t, k in keys:
            rc, hc = r.count(k), h.count(k)
            pt = out["per_term"].setdefault(t, {"ref": 0, "recalled": 0, "inserted": 0})
            pt["ref"] += rc
            pt["recalled"] += min(rc, hc)
            pt["inserted"] += max(0, hc - rc)
            out["ref_occurrences"] += rc
            out["recalled"] += min(rc, hc)
            out["unspoken_inserted"] += max(0, hc - rc)
    out["recall_pct"] = round(100.0 * out["recalled"] / out["ref_occurrences"], 1) if out["ref_occurrences"] else None
    return out


def turns(rows, gap_ms=300, max_ms=15000) -> list:
    out = []
    for r in rows:
        if out and r["start_ms"] - out[-1]["end_ms"] < gap_ms and r["end_ms"] - out[-1]["start_ms"] <= max_ms:
            out[-1]["end_ms"] = max(out[-1]["end_ms"], r["end_ms"])
            out[-1]["text"] += " " + r["text"]
        else:
            out.append(dict(r))
    return out


def read_terms(path) -> list:
    """[(term, kind)] from term<TAB>kind lines (kind = term | name | org | product, empty = term) or plain one term per
    line; '#' lines and a term<TAB>kind header are skipped."""
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            cols = [c.strip() for c in line.rstrip("\r\n").split("\t")]
            if not cols[0] or line.startswith("#") or cols[:2] == ["term", "kind"]:
                continue
            out.append((cols[0], (cols[1] if len(cols) > 1 else "") or "term"))
    return out


def read_list(path):
    return [t for t, _ in read_terms(path)]


def main():
    import httpx
    import soundfile as sf
    from common.registry import MODELS
    from scripts.meeting_eval import read_ref
    from scripts.sub_cer import score_text
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--terms", required=True)
    ap.add_argument("--wrong", required=True)
    ap.add_argument("--model", default="qwen_ko")
    a = ap.parse_args()
    audio, sr = sf.read(a.wav, dtype="int16")
    assert sr == SR, "16 kHz mono expected (convert with ffmpeg -ar 16000 -ac 1)"
    if audio.ndim > 1:
        audio = audio.mean(1).astype(np.int16)
    real, wrong = read_list(a.terms), read_list(a.wrong)
    ts = turns(read_ref(a.ref))
    url = f"http://127.0.0.1:{MODELS[a.model]['port']}/transcribe"
    res = {"model": a.model, "turns": len(ts), "conditions": {}}
    os.makedirs(a.out, exist_ok=True)
    for cond, terms in (("none", []), ("real", real), ("wrong", wrong)):
        hyps = []
        for t in ts:
            seg = audio[t["start_ms"] * SR // 1000:t["end_ms"] * SR // 1000]
            r = httpx.post(url, content=seg.astype("<i2").tobytes(), params={"terms": ",".join(terms)}, timeout=120)
            hyps.append((r.json().get("text") or "").strip())
        pairs = [(t["text"], h) for t, h in zip(ts, hyps)]
        res["conditions"][cond] = {"cer": score_text(" ".join(p[0] for p in pairs), " ".join(p[1] for p in pairs)),
                                   "real_terms": term_stats(real, pairs), "wrong_terms": term_stats(wrong, pairs)}
        with open(os.path.join(a.out, f"hyp_{cond}.json"), "w") as f:
            json.dump([{"start_ms": t["start_ms"], "end_ms": t["end_ms"], "ref": t["text"], "hyp": h}
                       for t, h in zip(ts, hyps)], f, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "term_hint.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({c: {"cer": v["cer"]["cer"], "recall": v["real_terms"]["recall_pct"],
                          "inserted_real": v["real_terms"]["unspoken_inserted"],
                          "inserted_wrong": v["wrong_terms"]["unspoken_inserted"]}
                      for c, v in res["conditions"].items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
