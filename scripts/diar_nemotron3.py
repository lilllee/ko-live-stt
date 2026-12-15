"""Whole-file and streaming diarization with nvidia/Nemotron-3-Diarization through Transformers (>= 5.27).
Runs in any env with transformers 5.27 (e.g. envs/whisper); NeMo 3.0.0 cannot load this checkpoint.

  envs/whisper/bin/python scripts/diar_nemotron3.py OUT_DIR WAV [WAV ...]

For each 16 kHz mono WAV writes OUT_DIR/<wav base>.nemotron3_offline.json (whole file in one forward) and
OUT_DIR/<wav base>.nemotron3_live.json (chunked, "low_latency" = 1.04 s input buffer) as
[{"start_ms", "end_ms", "speaker"}] (score with scripts/diar_score.py)."""
import json
import os
import sys
import time

MODEL = "nvidia/Nemotron-3-Diarization"


def segs_of(processor, logits, mask=None):
    d = processor.extract_speaker_dict(logits, mask)[0] if mask is not None else processor.extract_speaker_dict(logits)[0]
    out = [{"start_ms": round(s["Start"] * 1000), "end_ms": round(s["End"] * 1000), "speaker": f"S{s['Speaker']}"}
           for s in d]
    return sorted(out, key=lambda s: s["start_ms"])


def streaming_logits(model, processor, audio, sr, torch):
    def chunks():
        yield processor(audio[: processor.num_samples_first_audio_chunk], sampling_rate=sr, is_streaming=True,
                        is_first_audio_chunk=True)
        mel = processor.num_mel_frames_per_step
        start = processor.audio_chunk_start(mel)
        while (end := start + processor.num_samples_per_audio_chunk) <= audio.shape[0]:
            yield processor(audio[start:end], sampling_rate=sr, is_streaming=True, is_first_audio_chunk=False)
            mel += processor.num_mel_frames_per_step
            start = processor.audio_chunk_start(mel)
        yield processor(audio[start:], sampling_rate=sr, is_streaming=True, is_first_audio_chunk=False,
                        is_last_audio_chunk=True)

    cache, out = None, []
    for inp in chunks():
        inp = inp.to(model.device, dtype=model.dtype)
        o = model(**inp, speaker_cache=cache)
        out.append(o.logits)
        cache = o.speaker_cache
    return torch.cat(out, dim=1)


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    import soundfile as sf
    import torch
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor
    out_dir, wavs = argv[0], argv[1:]
    os.makedirs(out_dir, exist_ok=True)
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForAudioFrameClassification.from_pretrained(MODEL, device_map="auto")
    model.eval()
    sr = processor.feature_extractor.sampling_rate
    for w in wavs:
        audio, wsr = sf.read(w, dtype="float32")
        assert wsr == sr, (w, wsr, sr)
        base = os.path.splitext(os.path.basename(w))[0]
        for name in ("offline", "live"):
            t0 = time.time()
            with torch.inference_mode():
                if name == "offline":
                    inp = processor(audio, sampling_rate=sr).to(model.device, dtype=model.dtype)
                    segs = segs_of(processor, model(**inp).logits, inp.attention_mask)
                else:
                    processor.set_streaming_mode("low_latency")
                    segs = segs_of(processor, streaming_logits(model, processor, audio, sr, torch))
            json.dump(segs, open(os.path.join(out_dir, f"{base}.nemotron3_{name}.json"), "w"), indent=1)
            print(json.dumps({"candidate": f"nemotron3_{name}", "wav": base,
                              "speakers": len({s["speaker"] for s in segs}), "segments": len(segs),
                              "sec": round(time.time() - t0, 2)}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
