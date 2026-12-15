"""Experiment: post-meeting re-transcription ("회의 후 정리본") of a whole recording with long context.

  envs/gateway/bin/python scripts/retx_eval.py AUDIO.wav SUBS.vtt [--to 600] [--max-s 12 20 30] [--out results/acc_eval]

The recording is cut offline at the longest pause near each target length (the live endpointer cannot look ahead),
every chunk goes to the worker's /transcribe (qwen_ko 8116, cohere 8115), and the two are merged by the LAN LLM
like the live fuse mode. Each variant is scored against the subtitles with scripts/sub_cer.py rules."""
import argparse
import asyncio
import json
import os
import sys

import httpx
import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.sub_cer import parse_subs, score_text  # noqa: E402

SR, F = 16000, 512          # Silero frame: 32 ms
PORTS = {"qwen_ko": 8116, "cohere": 8115}


def vad_probs(audio: np.ndarray) -> np.ndarray:
    from server.gateway import SileroVAD
    v = SileroVAD()
    x = audio.astype(np.float32) / 32768.0
    return np.array([v.prob(x[i:i + F]) for i in range(0, len(x) - F + 1, F)])


def segments(probs: np.ndarray, max_s: float, min_s: float = None) -> list:
    """[(start_sample, end_sample)]: speech is split at the longest pause (frames < 0.35) whose middle lies between
    min_s and max_s after the chunk start; without any pause there, at the least speech-like frame. Leading silence of
    a chunk is skipped (0.2 s kept before the speech)."""
    min_s = min_s if min_s is not None else max_s / 2
    sil = probs < 0.35
    voiced = np.flatnonzero(probs >= 0.5)
    if not len(voiced):
        return []
    fps = SR / F
    out, cur, last = [], int(voiced[0]), int(voiced[-1]) + 1
    while cur < last:
        cur = max(0, cur - int(0.2 * fps))
        lo, hi = cur + int(min_s * fps), min(cur + int(max_s * fps), last)
        if hi >= last:
            out.append((cur * F, last * F)); break
        best, best_len, i = None, 0, lo
        while i < hi:
            if sil[i]:
                j = i
                while j < len(sil) and sil[j]:
                    j += 1
                if j - i >= best_len:
                    best, best_len = (i + j) // 2, j - i
                i = j
            else:
                i += 1
        cut = best if best is not None else lo + int(np.argmin(probs[lo:hi]))
        out.append((cur * F, cut * F))
        nxt = np.flatnonzero(probs[cut:] >= 0.5)
        if not len(nxt):
            break
        cur = cut + int(nxt[0])
    return out


async def transcribe(http, port, pcm) -> str:
    r = await http.post(f"http://127.0.0.1:{port}/transcribe", content=pcm.astype("<i2").tobytes(), timeout=120)
    r.raise_for_status()
    return (r.json().get("text") or "").strip()


async def run(audio, segs, fuse: bool) -> dict:
    from server.gateway import guard_text, llm_fuse
    out = {"qwen_ko": [], "cohere": [], "fuse": []}
    async with httpx.AsyncClient() as http:
        for a, b in segs:
            q, c = await asyncio.gather(transcribe(http, PORTS["qwen_ko"], audio[a:b]),
                                        transcribe(http, PORTS["cohere"], audio[a:b]))
            q = guard_text(q, final=True)[0] if q else q
            c = guard_text(c, final=True)[0] if c else c
            f = q
            if fuse and q and c and q != c:
                m = await llm_fuse(q, c, timeout=30)
                if m and 0.5 <= len(m) / max(1, len(q)) <= 1.6:
                    f = m
            out["qwen_ko"].append(q); out["cohere"].append(c); out["fuse"].append(f)
    return {k: " ".join(t for t in v if t) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio"); ap.add_argument("subs")
    ap.add_argument("--to", type=float, default=float("inf"))
    ap.add_argument("--max-s", type=float, nargs="+", default=[12, 20, 30])
    ap.add_argument("--no-fuse", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "acc_eval"))
    a = ap.parse_args()
    audio, sr = sf.read(a.audio, dtype="int16")
    assert sr == SR and audio.ndim == 1, "16 kHz mono expected (scripts/to_wav16k.py)"
    if a.to != float("inf"):
        audio = audio[:int(a.to * SR)]
    with open(a.subs, encoding="utf-8-sig") as f:
        ref = " ".join(c["text"] for c in parse_subs(f.read(), 0, len(audio) / SR))
    probs = vad_probs(audio)
    os.makedirs(a.out, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.audio))[0]
    rows = []
    for m in a.max_s:
        segs = segments(probs, m)
        hyps = asyncio.run(run(audio, segs, not a.no_fuse))
        lens = sorted((b - s) / SR for s, b in segs)
        for k, h in hyps.items():
            r = {"max_s": m, "variant": k, "chunks": len(segs), "len_med": round(lens[len(lens) // 2], 1),
                 **score_text(ref, h)}
            rows.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
            with open(os.path.join(a.out, f"{base}_retx{int(m)}_{k}.txt"), "w") as f:
                f.write(h)
    with open(os.path.join(a.out, f"{base}_retx.json"), "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
