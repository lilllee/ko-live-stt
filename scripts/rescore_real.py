"""Rescore results/<dir>/per_item.jsonl against the script reference plus accepted alternative spellings.

The repo's normaliser reads digits only in Sino-Korean ("3시" -> "삼시"), so a model writing "3시" for "세 시" or
"010-1234-5678" for "공일공 일이삼사 오육칠팔" is counted wrong although both spellings are correct. Alternatives are
listed per script line in data/real/<script>_alts.json; each item takes the reference with the fewest errors.
usage: rescore_real.py <per_item.jsonl> <alts.json> [out_summary.json]
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.textnorm import aggregate, score  # noqa: E402

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
alts = {int(k): v for k, v in json.load(open(sys.argv[2], encoding="utf-8")).items()}
variants = list(rows[0]["hyp"])
strict, lenient = {v: [] for v in variants}, {v: [] for v in variants}
for r in rows:
    refs = [r["ref"]] + alts.get(r["line"], [])
    for v in variants:
        h = r["hyp"][v]
        strict[v].append(score(r["ref"], h))
        cands = [score(ref, h) for ref in refs]
        lenient[v].append(min(cands, key=lambda s: s["norm_nospace"][0] / max(1, s["norm_nospace"][1])))
out = {v: {"strict": aggregate(strict[v]), "accept_alternatives": aggregate(lenient[v]), "n_items": len(rows)} for v in variants}
print("| variant | CER 공백 제외 (대체 표기 인정) | CER 공백 제외 (원문 표기만) |")
print("|---|---:|---:|")
for v in sorted(variants, key=lambda v: out[v]["accept_alternatives"]["norm_nospace"]):
    print(f"| {v} | {out[v]['accept_alternatives']['norm_nospace']:.2f}% | {out[v]['strict']['norm_nospace']:.2f}% |")
if len(sys.argv) > 3:
    json.dump(out, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
