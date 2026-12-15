"""Analyze recent recordings: level/spectrum per distinct utterance, then transcribe with several models via the gateway.
usage: analyze_recent.py <glob> [models comma-separated]"""
import glob
import json
import os
import sys
import urllib.request

import numpy as np
import soundfile as sf

pattern = sys.argv[1]
models = (sys.argv[2] if len(sys.argv) > 2 else "qwen_ko,cohere,whisper,nemotron_nemo,voxtral").split(",")

seen, uniq = set(), []
for f in sorted(glob.glob(pattern)):
    x, sr = sf.read(f, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    key = (len(x), round(float(np.abs(x).sum()), 2))
    if key in seen:
        continue
    seen.add(key)
    uniq.append((f, x))

print(len(uniq), "distinct utterances")
for f, x in uniq:
    rms = 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)
    X = np.abs(np.fft.rfft(x))
    fr = np.fft.rfftfreq(len(x), 1 / 16000)
    lo = X[fr < 300].sum() / X.sum()
    hi = X[fr > 4000].sum() / X.sum()
    print(f"\n{os.path.basename(f)}  {len(x) / 16000:.1f}s  rms={rms:.1f} dBFS  peak={np.abs(x).max():.2f}  <300Hz={lo:.2f}  >4kHz={hi:.2f}")
    for m in models:
        req = urllib.request.Request(f"http://127.0.0.1:8003/api/transcribe?model={m}",
                                     data=(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes(), method="POST")
        try:
            j = json.loads(urllib.request.urlopen(req, timeout=180).read())
        except Exception as e:
            print(f"   {m:14s} ERROR {e!r}")
            continue
        tag = f"[drop: {j['dropped']}] " if j.get("dropped") else ""
        raw = f"  <raw: {j['raw_text'][:50]}>" if j.get("raw_text") else ""
        print(f"   {m:14s} {tag}{j.get('text', '')}{raw}")
