"""Convert an original-layout Qwen3-ASR checkpoint (qwen-asr toolkit, keys `thinker.*`) into the transformers-native
"-hf" layout so it loads with the same engine as Qwen/Qwen3-ASR-1.7B-hf.

  envs/qwen/bin/python scripts/convert_qwen_orig_to_hf.py models/qwen3-asr-1.7b-ko-orig models/qwen3-asr-1.7b-ko-hf \
      --base models/qwen3-asr-1.7b-hf

Key mapping (checked against both headers, 2026-12-11):
  thinker.audio_tower.proj1.*  -> model.multi_modal_projector.linear_1.*
  thinker.audio_tower.proj2.*  -> model.multi_modal_projector.linear_2.*
  thinker.audio_tower.*        -> model.audio_tower.*
  thinker.model.*              -> model.language_model.*
  thinker.lm_head.weight       -> lm_head.weight   (kept only if it differs from embed_tokens; else tied)
Config, processor and tokenizer files are copied from the base -hf model (same architecture, full-parameter fine-tune),
with tie_word_embeddings adjusted to what the checkpoint actually contains.
"""
import argparse
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--base", required=True)
a = ap.parse_args()

sd = load_file(os.path.join(a.src, "model.safetensors"))
out, unmapped = {}, []
for k, v in sd.items():
    if k.startswith("thinker.audio_tower.proj1."):
        nk = k.replace("thinker.audio_tower.proj1.", "model.multi_modal_projector.linear_1.")
    elif k.startswith("thinker.audio_tower.proj2."):
        nk = k.replace("thinker.audio_tower.proj2.", "model.multi_modal_projector.linear_2.")
    elif k.startswith("thinker.audio_tower."):
        nk = k.replace("thinker.audio_tower.", "model.audio_tower.")
    elif k.startswith("thinker.model."):
        nk = k.replace("thinker.model.", "model.language_model.")
    elif k == "thinker.lm_head.weight":
        nk = "lm_head.weight"
    else:
        unmapped.append(k); continue
    out[nk] = v.contiguous()
if unmapped:
    raise SystemExit(f"unmapped keys: {unmapped[:10]}")

base_sd_keys = None
with open(os.path.join(a.base, "model.safetensors"), "rb") as f:
    import struct
    n = struct.unpack("<Q", f.read(8))[0]; base_sd_keys = set(json.loads(f.read(n))) - {"__metadata__"}
tied = "lm_head.weight" not in out or torch.equal(out["lm_head.weight"], out["model.language_model.embed_tokens.weight"])
if tied:
    out.pop("lm_head.weight", None)
missing = base_sd_keys - set(out); extra = set(out) - base_sd_keys
print(f"tensors: {len(out)}  lm_head tied to embeddings: {tied}  missing vs base: {sorted(missing)[:5]}  extra: {sorted(extra)[:5]}")
if missing:
    raise SystemExit("conversion incomplete")

os.makedirs(a.dst, exist_ok=True)
for fn in os.listdir(a.base):
    if fn.endswith((".json", ".jinja", ".txt")) and fn != "model.safetensors.index.json":
        shutil.copy(os.path.join(a.base, fn), os.path.join(a.dst, fn))
cfg = json.load(open(os.path.join(a.dst, "config.json")))
tc = cfg.get("text_config", cfg)
tc["tie_word_embeddings"] = bool(tied)
cfg["tie_word_embeddings"] = bool(tied)
json.dump(cfg, open(os.path.join(a.dst, "config.json"), "w"), indent=2)
save_file(out, os.path.join(a.dst, "model.safetensors"), metadata={"format": "pt", "converted_from": a.src})
print("written", a.dst)
