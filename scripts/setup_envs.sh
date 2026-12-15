#!/usr/bin/env bash
# Creates one isolated venv per model under envs/. Re-runnable. GB10 (aarch64, CUDA 13) : torch 2.13.0+cu130.
set -euo pipefail
B="$(cd "$(dirname "$0")/.." && pwd)"; cd "$B"
COMMON="soundfile numpy fastapi uvicorn[standard] websockets psutil"
mk() { # name, extra pip args...
  local n="$1"; shift
  [ -d "envs/$n" ] || uv venv --python 3.12 "envs/$n"
  VIRTUAL_ENV="$B/envs/$n" uv pip install torch==2.13.0 torchaudio --torch-backend=auto
  VIRTUAL_ENV="$B/envs/$n" uv pip install $COMMON "$@"
}
mk nemotron  "transformers==5.27.0" accelerate librosa
mk whisper   "transformers==5.27.0" accelerate librosa
mk qwen      "transformers==5.27.0" accelerate librosa
mk voxtral   "transformers==5.27.0" accelerate librosa "mistral-common[audio]>=1.13" pillow
[ -d third_party/VibeVoice ] || git clone --depth 1 https://github.com/microsoft/VibeVoice.git third_party/VibeVoice
mk vibevoice -e third_party/VibeVoice
# gateway: no torch needed (CPU onnxruntime for Silero VAD)
[ -d envs/gateway ] || uv venv --python 3.12 envs/gateway
VIRTUAL_ENV="$B/envs/gateway" uv pip install fastapi "uvicorn[standard]" websockets numpy soundfile onnxruntime psutil httpx
for n in nemotron whisper qwen voxtral vibevoice; do envs/$n/bin/python -c "import torch,transformers;print('$n torch',torch.__version__,'cuda',torch.cuda.is_available(),'transformers',transformers.__version__)"; done
# ---- added 2026-12-11: extra candidates
mk cohere    "transformers==5.27.0" accelerate librosa            # Cohere Transcribe 2.0 (cohere_asr_v2 is in transformers 5.27)
# NVIDIA NeMo Speech runtime for the Nemotron .nemo checkpoint (official cache-aware streaming, batched streams)
mk nemo      "nemo-toolkit[asr]"
# ---- added 2026-12-13: live speaker diarization worker (Nemotron 3 Diarization through Transformers 5.27; NeMo 3.0.0 cannot load it)
mk diar      "transformers==5.27.0" safetensors
