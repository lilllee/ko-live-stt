"""Transcription accuracy against human-made subtitles (meeting-like videos with real captions).

  envs/gateway/bin/python scripts/sub_cer.py SUBS.srt|.vtt --session <id> [--from S] [--to S]
  envs/gateway/bin/python scripts/sub_cer.py SUBS.srt --text hyp.txt

The hypothesis is one meeting session (results/sessions, every source, final texts in time order) or a text file.
--from/--to cut the subtitles to the part of the video that was played (seconds of video time).
CER = character edit distance / reference characters after common/textnorm normalisation with spaces removed
(punctuation, spacing and number spelling do not count). Human subtitles often drop fillers ("어", "음") and
repetitions, so the absolute CER is pessimistic; compare settings against each other on the same clip."""
import argparse
import html
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.textnorm import edit_distance, normalize  # noqa: E402

TIME = re.compile(r"(\d+):(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(\d+):(\d{2}):(\d{2})[.,](\d{3})")


def _sec(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_subs(text: str, from_s: float = 0.0, to_s: float = float("inf")) -> list:
    """SRT or WebVTT -> [{start_s, end_s, text}] for cues that start inside [from_s, to_s). Markup is removed; a
    line repeated from the previous cue (YouTube rolling captions) is dropped."""
    cues, cur, prev_lines = [], None, []
    for line in text.splitlines() + [""]:
        m = TIME.search(line)
        if m:
            g = m.groups()
            cur = {"start_s": _sec(*g[:4]), "end_s": _sec(*g[4:]), "lines": []}
        elif cur is not None and line.strip():
            t = html.unescape(re.sub(r"<[^>]+>", "", html.unescape(line))).strip()   # tags may come escaped
            if t:
                cur["lines"].append(t)
        elif cur is not None:
            lines = [ln for ln in cur["lines"] if ln not in prev_lines]
            if cur["lines"]:
                prev_lines = cur["lines"]
            if lines and from_s <= cur["start_s"] < to_s:
                cues.append({"start_s": cur["start_s"], "end_s": cur["end_s"], "text": " ".join(lines)})
            cur = None
    return cues


def score_text(ref: str, hyp: str) -> dict:
    r, h = normalize(ref).replace(" ", ""), normalize(hyp).replace(" ", "")
    e = edit_distance(h, r)
    return {"errors": e, "ref_chars": len(r), "hyp_chars": len(h), "cer": round(100.0 * e / max(len(r), 1), 2)}


def hyp_from_session(sessions_dir: str, sid: str) -> str:
    from server.mvp.store import SessionStore
    return " ".join(u["text"] for u in SessionStore(sessions_dir).utterances(sid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subs")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--session")
    g.add_argument("--text")
    ap.add_argument("--sessions-dir", default=os.path.join(ROOT, "results", "sessions"))
    ap.add_argument("--from", dest="from_s", type=float, default=0.0)
    ap.add_argument("--to", dest="to_s", type=float, default=float("inf"))
    a = ap.parse_args()
    with open(a.subs, encoding="utf-8-sig") as f:
        ref = " ".join(c["text"] for c in parse_subs(f.read(), a.from_s, a.to_s))
    if a.session:
        hyp = hyp_from_session(a.sessions_dir, a.session)
    else:
        with open(a.text, encoding="utf-8") as f:
            hyp = f.read()
    print(json.dumps({"subs": a.subs, "hyp": a.session or a.text, **score_text(ref, hyp)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
