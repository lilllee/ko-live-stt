"""FLEURS ko_kr dev (226 utterances) — the common test set. Files are read from data/ (a symlink to the
original Nemotron test folder, which is never modified)."""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def load_fleurs_dev(limit=None):
    """Returns [(wav_path, raw_reference)] sorted by file name. Column 3 of dev.tsv is the raw transcription."""
    rows = list(csv.reader(open(os.path.join(DATA, "dev.tsv"), encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
    items = sorted((os.path.join(DATA, "fleurs_dev", "dev", r[1]), r[2]) for r in rows)
    items = [x for x in items if os.path.exists(x[0])]
    return items[:limit] if limit else items


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def dist(xs, nd=1):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), nd), "p50": round(pct(xs, 50), nd),
            "p95": round(pct(xs, 95), nd), "p99": round(pct(xs, 99), nd), "max": round(max(xs), nd)}
