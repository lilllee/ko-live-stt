"""Effect of leading/trailing silence padding on short real utterances, per model (via the gateway, guards on).
usage: pad_test.py model1,model2 file1.wav file2.wav ..."""
import json
import sys
import urllib.request

import numpy as np
import soundfile as sf

models = sys.argv[1].split(",")
files = sys.argv[2:]
PADS = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.0, 0.5), (0.5, 0.5), (1.0, 1.0)]


def tx(m, x):
    req = urllib.request.Request(f"http://127.0.0.1:8003/api/transcribe?model={m}&gate=0",
                                 data=(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes(), method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=180).read()).get("text", "")


for f in files:
    x, _ = sf.read(f, dtype="float32")
    print(f"\n### {f.split('/')[-1]}  {len(x) / 16000:.1f}s")
    for m in models:
        for pre, post in PADS:
            y = np.concatenate([np.zeros(int(pre * 16000), np.float32), x, np.zeros(int(post * 16000), np.float32)])
            print(f"  {m:14s} pre={pre:.1f} post={post:.1f} | {tx(m, y)}")
