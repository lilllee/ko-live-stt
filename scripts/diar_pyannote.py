"""Whole-file diarization with pyannote speaker-diarization-community-1. Runs in envs/pyannote.

  envs/pyannote/bin/python scripts/diar_pyannote.py OUT_DIR WAV[:N] [WAV[:N] ...]

For each 16 kHz mono WAV writes OUT_DIR/<wav base>.pyannote_<setting>.json as [{"start_ms", "end_ms", "speaker"}]
(score with scripts/diar_score.py) for the settings
  auto      speaker count estimated
  min2max5  min_speakers=2, max_speakers=5 (guards against "2 people judged as 1")
  fixedN    num_speakers=N, only when :N is given (N = people who actually spoke)
Audio is passed as a waveform tensor (no file decoding backend needed); usage telemetry is switched off."""
import json
import os
import sys
import time

os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    import soundfile as sf
    import torch
    from pyannote.audio import Pipeline
    out_dir, items = argv[0], argv[1:]
    os.makedirs(out_dir, exist_ok=True)
    pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=os.environ.get("HF_TOKEN"))
    pipe.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    for it in items:
        wav, _, n = it.partition(":")
        a, sr = sf.read(wav, dtype="float32")
        audio = {"waveform": torch.from_numpy(a).unsqueeze(0), "sample_rate": sr}
        settings = [("auto", {}), ("min2max5", {"min_speakers": 2, "max_speakers": 5})]
        if n:
            settings.append((f"fixed{n}", {"num_speakers": int(n)}))
        base = os.path.splitext(os.path.basename(wav))[0]
        for name, kw in settings:
            t0 = time.time()
            res = pipe(audio, **kw)
            ann = getattr(res, "speaker_diarization", res)
            segs = [{"start_ms": round(t.start * 1000), "end_ms": round(t.end * 1000), "speaker": str(spk)}
                    for t, _, spk in ann.itertracks(yield_label=True)]
            segs.sort(key=lambda s: s["start_ms"])
            json.dump(segs, open(os.path.join(out_dir, f"{base}.pyannote_{name}.json"), "w"), indent=1)
            print(json.dumps({"candidate": f"pyannote_{name}", "wav": base,
                              "speakers": len({s["speaker"] for s in segs}), "segments": len(segs),
                              "sec": round(time.time() - t0, 2)}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
