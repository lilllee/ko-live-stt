"""Microsoft VibeVoice-ASR-Streaming-7B — native streaming (chunk-synchronous LLM decoding), official repo code.

Uses the same three calls as the official FastAPI demo: init_streaming_state -> encode_speech(window) ->
streaming_generate_step. The model works at its own sample rate (24 kHz), so the 16 kHz input is resampled.
The checkpoint is streaming-only: "offline" transcription = the same chunk loop run over the whole file.
"""
import json
import os
import re
import threading

import numpy as np
import torch
from scipy.signal import resample_poly

from .base import SR, Engine, Session


class VibeVoiceSession(Session):
    def __init__(self, eng):
        self.e = eng
        self.audio = np.zeros(0, np.float32)      # 16 kHz
        self.lock = threading.Lock()
        with eng.gpu:
            self.stream = eng.model.init_streaming_state(eng.tokenizer, context_info=None)
        self.k = 0                                # chunks decoded so far
        self.texts = []

    def feed(self, pcm):
        with self.lock:
            self.audio = np.concatenate([self.audio, pcm.astype(np.float32, copy=False)])

    def _window(self, flush):
        """Window k at the model rate, or None if not enough audio yet."""
        e = self.e
        with self.lock:
            a16 = self.audio
        n_model = int(len(a16) * e.sr / SR)
        start = self.k * e.chunk
        if n_model - start >= e.window:
            pass
        elif not (flush and n_model - start > 0):
            return None
        # resample only the part that is needed (with 0.1 s margin on the left for the filter)
        s16 = max(0, int(start * SR / e.sr) - SR // 10)
        seg = resample_poly(a16[s16:], e.up, e.down).astype(np.float32)
        off = start - int(s16 * e.sr / SR)
        w = np.zeros(e.window, np.float32)
        part = seg[off: off + e.window]
        w[: len(part)] = part
        return w

    def _advance(self, w):
        e = self.e
        with e.gpu, torch.inference_mode():
            feats = e.model.encode_speech(torch.from_numpy(w).to(e.device).unsqueeze(0))
            text, _ = e.model.streaming_generate_step(audio_features=feats, streaming_state=self.stream,
                                                      tokenizer=e.tokenizer, max_new_tokens=256, temperature=0.0)
        self.texts.append(text)
        self.k += 1

    def text(self):
        return self.e.clean("".join(self.texts))

    def step(self):
        w = self._window(False)
        if w is None:
            return None
        self._advance(w)
        return self.text(), int(1000 * min(self.k * self.e.chunk / self.e.sr, len(self.audio) / SR))

    def finish(self):
        while True:
            w = self._window(True)
            if w is None:
                break
            self._advance(w)
        return self.text().strip()


class VibeVoiceEngine(Engine):
    name = "vibevoice"
    title = "VibeVoice-ASR-Streaming-7B"
    native_streaming = True

    def __init__(self):
        self.gpu = threading.Lock()

    def load(self, model_dir):
        from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
        from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor
        cfg = json.load(open(os.path.join(model_dir, "preprocessor_config.json")))
        self.sr = cfg["target_sample_rate"]
        frame = cfg["speech_tok_compress_ratio"]
        self.chunk = cfg["chunk_frames"] * frame
        self.window = self.chunk + cfg["lookahead_frames"] * frame
        g = np.gcd(self.sr, SR)
        self.up, self.down = self.sr // g, SR // g
        proc = VibeVoiceASRProcessor.from_pretrained(model_dir)
        self.tokenizer = proc.tokenizer
        self.device = "cuda"
        self.model = VibeVoiceASRForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
        c, l = 1000 * self.chunk / self.sr, 1000 * (self.window - self.chunk) / self.sr
        self.streaming_kind = f"네이티브 스트리밍 (청크 {c:.0f} ms + lookahead {l:.0f} ms, 화자 태그 포함 출력, 한국어는 띄어쓰기 없이 출력)"
        self.params = {"chunk_ms": round(c), "lookahead_ms": round(l), "model_sample_rate": self.sr,
                       "dtype": "bfloat16", "language": "auto (모델에 언어 지정 옵션 없음)"}

    @staticmethod
    def clean(text: str) -> str:
        """Keep only the spoken content: drop <|...|> control tokens and "[Speaker N]"-style tags."""
        t = re.sub(r"<\|[^|]*\|>", " ", text)
        t = re.sub(r"\[\s*(?:speaker|spk|화자)[^\]]*\]\s*:?", " ", t, flags=re.I)
        t = re.sub(r"\bSpeaker\s*\d+\s*:", " ", t)                       # "Speaker 0:" (the format it really emits)
        t = re.sub(r"\[(?:Silence|Music|Noise|Laughter|Applause|Unintelligible|Environmental Sounds?|[A-Za-z ]{3,24})\]", " ", t)
        return re.sub(r"\s+", " ", t).strip()

    def transcribe(self, audio):
        s = VibeVoiceSession(self)
        s.feed(audio)
        return s.finish()

    def new_session(self, det=False):
        return VibeVoiceSession(self)
