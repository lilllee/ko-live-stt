"""Offline (whole-file) Sortformer diarization as the reference for scripts/diar_eval.py. Runs in envs/nemo.

  envs/nemo/bin/python scripts/diar_offline_ref.py <16k mono wav> <out.json>

Writes [{"start_ms", "end_ms", "speaker"}] from Streaming Sortformer 4spk v2 (the live model until 2026-12-13).
The live worker now runs Nemotron 3 Diarization: for a same-model reference ("how much do the streaming labels lose
against the model seeing the whole file") use scripts/diar_nemotron3.py (<name>.nemotron3_offline.json) instead.
A human-labelled reference can be dropped in with the same JSON shape."""
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    import torch
    from nemo.collections.asr.models import SortformerEncLabelModel
    path = sorted(glob.glob(os.path.join(ROOT, "models", "diar-sortformer-4spk-v2", "*.nemo")))[0]
    m = SortformerEncLabelModel.restore_from(path, map_location="cuda" if torch.cuda.is_available() else "cpu")
    m.eval()
    # offline-like streaming config: very long chunks, so the model sees (nearly) the whole file at once
    sm = m.sortformer_modules
    sm.chunk_len, sm.chunk_right_context, sm.chunk_left_context = 340, 40, 1
    sm.fifo_len, sm.spkcache_update_period, sm.spkcache_len = 40, 300, 188
    if hasattr(sm, "_check_streaming_parameters"):
        sm._check_streaming_parameters()
    out = m.diarize(audio=[sys.argv[1]], batch_size=1)
    segs = out[0] if out and isinstance(out[0], list) else out
    ref = []
    for s in segs:
        a, b, spk = str(s).split()[:3]
        ref.append({"start_ms": round(float(a) * 1000), "end_ms": round(float(b) * 1000),
                    "speaker": "R" + re.sub(r"\D", "", spk)})
    ref.sort(key=lambda r: r["start_ms"])
    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True)
    json.dump(ref, open(sys.argv[2], "w"), indent=1)
    print(f"{sys.argv[2]}: {len(ref)} segments, speakers {sorted({r['speaker'] for r in ref})}")


if __name__ == "__main__":
    main()
