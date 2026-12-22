"""Nemotron 3 Diarization's raw 10 ms speaker probabilities, whole file and streamed (Phase 4-2 follow-up).

  HF_HUB_OFFLINE=1 envs/diar/bin/python scripts/diar_raw_probs.py OUT_DIR NAME=WAV

Same model calls as scripts/diar_nemotron3.py (whose segment files are probability > 0.5 per speaker, overlaps kept),
but the probabilities themselves are written: OUT_DIR/NAME.raw_offline.npy and NAME.raw_live.npy, float32
[10 ms frames, 8 speakers], plus the segments each gives (NAME.raw_*.json) to compare with stored ones. Loads its own copy of the local
checkpoint; the running worker is not touched."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.registry import DIAR  # noqa: E402
from scripts.diar_nemotron3 import segs_of, streaming_logits  # noqa: E402


def main(argv):
    if len(argv) != 2 or "=" not in argv[1]:
        sys.exit(__doc__)
    import soundfile as sf
    import torch
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor
    out, (name, wav) = argv[0], argv[1].split("=", 1)
    os.makedirs(out, exist_ok=True)
    d = os.path.join(ROOT, DIAR["dir"])
    proc = AutoProcessor.from_pretrained(d)
    model = AutoModelForAudioFrameClassification.from_pretrained(d).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    audio, sr = sf.read(wav, dtype="float32")
    assert sr == proc.feature_extractor.sampling_rate and audio.ndim == 1, (sr, audio.shape)
    for mode in ("offline", "live"):
        with torch.inference_mode():
            if mode == "offline":
                inp = proc(audio, sampling_rate=sr).to(model.device, dtype=model.dtype)
                lg, mask = model(**inp).logits, inp.attention_mask
                segs = segs_of(proc, lg, mask)
            else:
                proc.set_streaming_mode("low_latency")
                lg = streaming_logits(model, proc, audio, sr, torch)
                segs = segs_of(proc, lg)
        p = lg[0].sigmoid().float().cpu().numpy()
        np.save(os.path.join(out, f"{name}.raw_{mode}.npy"), p)
        json.dump(segs, open(os.path.join(out, f"{name}.raw_{mode}.json"), "w"), indent=1)
        print(json.dumps({"mode": mode, "frames": len(p), "speakers_over_0.5": int((p > 0.5).any(0).sum()),
                          "segments": len(segs), "mel_per_step": int(proc.num_mel_frames_per_step)}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
