"""Print a markdown table of per-item results (reference, hypotheses, per-item CER accepting alternative spellings).
usage: real_table.py <per_item.jsonl> <alts.json> [variant ...]"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.textnorm import score  # noqa: E402

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
alts = {int(k): v for k, v in json.load(open(sys.argv[2], encoding="utf-8")).items()}
variants = sys.argv[3:] or ["qwen_ko", "fusion:qwen_ko+cohere", "cohere"]


def cer(r, h):
    best = min((score(ref, h)["norm_nospace"] for ref in [r["ref"]] + alts.get(r["line"], [])),
               key=lambda s: s[0] / max(1, s[1]))
    return 100 * best[0] / max(1, best[1])


print()
print("| # | 정답 | " + " | ".join(variants) + " |")
print("|---|---|" + "---|" * len(variants))
for i, r in enumerate(rows, 1):
    cells = []
    for v in variants:
        h = r["hyp"][v].replace("|", "/")
        cells.append(f"{h} ({cer(r, h):.0f}%)")
    ref = r["ref"]
    print(f"| {i} | {ref} | " + " | ".join(cells) + " |")
print()
print("괄호 안은 그 항목의 CER(대체 표기 인정). 같은 문장이 두 번 나온 것은 두 번 읽은 것이다.")
