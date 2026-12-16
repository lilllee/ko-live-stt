"""Re-label a finished meeting's speakers from a few lines the user labeled by hand ("나머지 자동 정리").

The gateway runs this file as a short-lived process in envs/cohere (torch) and sends one request on stdin:
  one JSON line {"spans": [[start_ms, end_ms], ...], "examples": {"S1": [span index, ...], ...}}
  then every span's audio back to back, s16le 16 kHz mono (span_samples() of each)
and reads one JSON object from stdout: {"labels": [[speaker, unsure], ...], "ms": n}, one per span, in order.

Each span's voice is embedded (ReDimNet2) and gets the speaker whose examples' mean it is closest to. Voice features
exist only in this process's memory: they are never written, returned or logged, and nothing is kept between meetings.
Runs on the CPU, so live meetings keep the GPU. No network: code in third_party/, weights in models/."""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SR = 16000
MIN_EXAMPLES = 2          # labeled lines per speaker (1 was often worse than no re-labeling, 2026-12-15)
MIN_EXAMPLE_MS = 1000     # a shorter line says too little about a voice to be an example
MAX_MS = 10000            # audio used per line (from its start)
MARGIN = 0.05             # closest and second closest speaker nearer than this = "확인 필요"
SHORT_MS = 1000           # shorter lines are labeled too, but always "확인 필요"
WEIGHTS = os.path.join(ROOT, "models", "redimnet2", "b3-vb2+vox2+cnc2_v0-lm.pt")


def span_samples(a_ms, b_ms):
    return max(0, min(b_ms - a_ms, MAX_MS)) * SR // 1000


def assign(E, durs_ms, examples, margin=MARGIN):
    """Unit-norm rows E -> [(speaker, unsure)]; example rows keep the user's speaker and are never unsure."""
    names = sorted(examples)
    C = np.stack([E[examples[k]].mean(0) for k in names])
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
    fixed = {i: k for k in names for i in examples[k]}
    out = []
    for i, s in enumerate(E @ C.T):
        if i in fixed:
            out.append((fixed[i], False)); continue
        o = np.argsort(-s)
        out.append((names[o[0]], bool(durs_ms[i] < SHORT_MS or (len(o) > 1 and s[o[0]] - s[o[1]] < margin))))
    return out


def load_model(weights=WEIGHTS):
    import torch
    sys.path.insert(0, os.path.join(ROOT, "third_party", "redimnet2"))
    from redimnet2.redimnet2 import ReDimNet2Wrap
    d = torch.load(weights, map_location="cpu", weights_only=True)
    m = ReDimNet2Wrap(**d["model_config"])
    m.load_state_dict(d["state_dict"])
    return m.eval()


def embed(model, clips):
    import torch
    out = []
    with torch.inference_mode():
        for x in clips:
            if len(x) < SR // 2:                 # under 0.5 s: repeat up to it, the model needs some frames
                x = np.resize(x, SR // 2) if len(x) else np.zeros(SR // 2, np.float32)
            e = model(torch.from_numpy(np.ascontiguousarray(x, np.float32))[None]).float().numpy()[0]
            out.append(e / (np.linalg.norm(e) + 1e-9))
    return np.stack(out)


def main():
    t = time.perf_counter()
    os.nice(10)                                      # live meetings first
    real, sys.stdout = sys.stdout, sys.stderr        # library prints must not end up in the answer
    req = json.loads(sys.stdin.buffer.readline())
    x = np.frombuffer(sys.stdin.buffer.read(), "<i2").astype(np.float32) / 32768
    n = [span_samples(a, b) for a, b in req["spans"]]
    if sum(n) != len(x):
        sys.exit(f"audio is {len(x)} samples, spans need {sum(n)}")
    import torch
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    E = embed(load_model(), np.split(x, np.cumsum(n)[:-1]))
    labels = assign(E, [b - a for a, b in req["spans"]], req["examples"])
    json.dump({"labels": labels, "ms": round(1000 * (time.perf_counter() - t))}, real)


if __name__ == "__main__":
    main()
