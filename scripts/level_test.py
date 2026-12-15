"""Effect of input peak level on short real utterances (server gain off, gate off).
usage: level_test.py model1,model2 file1.wav ..."""
import json
import sys
import urllib.request

import numpy as np
import soundfile as sf

models = sys.argv[1].split(",")


def tx(m, x):
    req = urllib.request.Request(f"http://127.0.0.1:8003/api/transcribe?model={m}&gate=0&gain=0",
                                 data=(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes(), method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=180).read()).get("text", "")


for f in sys.argv[2:]:
    x, _ = sf.read(f, dtype="float32")
    pk = float(np.abs(x).max())
    print(f"\n### {f.split('/')[-1]}  peak {pk:.3f}")
    for tgt in [None, 0.5, 0.9]:
        y = x if tgt is None else x * (tgt / pk)
        outs = "  ".join(f"{m}={tx(m, y)!r}" for m in models)
        print(f"   peak->{tgt}: {outs}")
