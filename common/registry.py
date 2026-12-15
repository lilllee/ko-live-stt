"""Single place that lists the models: weights directory, venv, worker port, engine class."""
import os

MODELS = {
    "nemotron": {"title": "Nemotron 3.5 ASR Streaming 0.6B", "hf": "nvidia/nemotron-3.5-asr-streaming-0.6b",
                 "dir": "models/nemotron-3.5-asr-streaming-0.6b", "env": "nemotron", "port": 8110, "params_b": 0.6},
    "qwen": {"title": "Qwen3-ASR-1.7B", "hf": "Qwen/Qwen3-ASR-1.7B-hf",
             "dir": "models/qwen3-asr-1.7b-hf", "env": "qwen", "port": 8111, "params_b": 1.7},
    "whisper": {"title": "Whisper Large V3", "hf": "openai/whisper-large-v3",
                "dir": "models/whisper-large-v3", "env": "whisper", "port": 8112, "params_b": 1.55},
    "voxtral": {"title": "Voxtral Mini 4B Realtime 2602", "hf": "mistralai/Voxtral-Mini-4B-Realtime-2602",
                "dir": "models/voxtral-mini-4b-realtime", "env": "voxtral", "port": 8113, "params_b": 4.4},
    "vibevoice": {"title": "VibeVoice-ASR-Streaming-7B", "hf": "microsoft/VibeVoice-ASR-Streaming-7B",
                  "dir": "models/vibevoice-asr-streaming-7b", "env": "vibevoice", "port": 8114, "params_b": 7.0},
    "cohere": {"title": "Cohere Transcribe 2.0 (2B)", "hf": "CohereLabs/cohere-transcribe-2.0",
               "dir": "models/cohere-transcribe-2.0", "env": "cohere", "port": 8115, "params_b": 2.0},
    "qwen_ko": {"title": "Qwen3-ASR-1.7B-ko (TeamUNIVA 한국어 파인튜닝)", "hf": "TeamUNIVA/qwen3_asr_1.7b_ko",
                "dir": "models/qwen3-asr-1.7b-ko-hf", "env": "qwen", "port": 8116, "params_b": 1.7,
                "note": "원본 qwen-asr 레이아웃 체크포인트를 scripts/convert_qwen_orig_to_hf.py 로 -hf 레이아웃으로 변환해 사용"},
    "nemotron_nemo": {"title": "Nemotron 3.5 ASR Streaming 0.6B (NeMo 런타임)", "hf": "nvidia/nemotron-3.5-asr-streaming-0.6b",
                      "dir": "models/nemotron-nemo", "env": "nemo", "port": 8117, "params_b": 0.6},
}

# Cloud STT for a MEASUREMENT only (phase 4, 2026-12-14): the microphone audio of these models LEAVES THE MACHINE. They
# exist only while STT_CLOUD_TEST=1 is set for the gateway and the worker (server/cloud_worker.py, envs/gateway), so the
# page cannot offer them by accident. No weights, no GPU; the gateway never writes their audio to a session.
CLOUD_MODELS = {
    "cloud_dg": {"title": "[외부 전송] Deepgram nova-3 (ko)", "provider": "deepgram", "cloud": True, "env": "gateway", "port": 8120},
    "cloud_aai": {"title": "[외부 전송] AssemblyAI STT-3.7 realtime (ko)", "provider": "assembly", "cloud": True, "env": "gateway",
                  "port": 8121},
}
if os.environ.get("STT_CLOUD_TEST") == "1":
    MODELS.update(CLOUD_MODELS)


def make_engine(name: str):
    if name == "nemotron":
        from engines.nemotron import NemotronEngine
        return NemotronEngine()
    if name == "qwen":
        from engines.qwen import QwenEngine
        return QwenEngine()
    if name == "whisper":
        from engines.whisper import WhisperEngine
        return WhisperEngine()
    if name == "voxtral":
        from engines.voxtral import VoxtralEngine
        return VoxtralEngine()
    if name == "vibevoice":
        from engines.vibevoice import VibeVoiceEngine
        return VibeVoiceEngine()
    if name == "cohere":
        from engines.cohere import CohereEngine
        return CohereEngine()
    if name == "qwen_ko":
        from engines.qwen import QwenEngine
        e = QwenEngine(); e.name = "qwen_ko"; e.title = MODELS["qwen_ko"]["title"]
        return e
    if name == "nemotron_nemo":
        from engines.nemotron_nemo import NemotronNemoEngine
        return NemotronNemoEngine()
    raise KeyError(name)


# Speaker diarization worker for the MVP (not an ASR model: kept out of MODELS so it never shows in the model list).
DIAR = {"name": "diar", "title": "Nemotron 3 Diarization (streaming, 8 speakers)", "hf": "nvidia/Nemotron-3-Diarization",
        "dir": "models/nemotron3-diarization", "env": "diar", "port": 8118}
