"""OpenAI Whisper Large V3 — offline model. Streaming is PSEUDO: the utterance so far is re-decoded every interval."""
import threading

import numpy as np
import torch
from transformers import AutoProcessor, WhisperForConditionalGeneration

from .base import SR, Engine, RedecodeSession

WIN = 30 * SR


class WhisperEngine(Engine):
    name = "whisper"
    title = "Whisper Large V3"
    native_streaming = False
    supports_terms = True        # initial prompt (prompt_ids) biases the decoder toward the listed words

    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self.lock = threading.Lock()

    def load(self, model_dir):
        self.proc = AutoProcessor.from_pretrained(model_dir)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float16).to("cuda").eval()
        self.streaming_kind = f"유사 스트리밍 (네이티브 아님: {self.interval_s:g}초마다 발화 전체 재인식)"
        self.params = {"redecode_interval_s": self.interval_s, "dtype": str(self.model.dtype), "language": "ko", "window_s": 30}

    @torch.inference_mode()
    def _window(self, audio, terms=None):
        feats = self.proc(audio, sampling_rate=SR, return_tensors="pt").input_features.to("cuda", dtype=self.model.dtype)
        kw = {}
        prompt = None
        if terms:
            prompt = "용어: " + ", ".join(terms)
            kw["prompt_ids"] = self.proc.get_prompt_ids(prompt, return_tensors="pt").to("cuda")
        # decoder context (start tokens + prompt) + new tokens must stay within Whisper's 448 positions
        max_new = 440 if not terms else max(64, 440 - int(kw["prompt_ids"].shape[-1]) - 8)
        with self.lock:
            ids = self.model.generate(feats, language="ko", task="transcribe", max_new_tokens=max_new, **kw)
        text = self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        if prompt and text.startswith(prompt):       # some versions keep the prompt in the decoded output
            text = text[len(prompt):].strip()
        return text

    def transcribe(self, audio, terms=None):
        return " ".join(self._window(audio[i:i + WIN], terms) for i in range(0, max(len(audio), 1), WIN)).strip()

    def new_state(self):
        return {}

    def decode(self, audio, state, final):
        return self.transcribe(audio, state.get("terms"))

    def new_session(self, det=False):
        return RedecodeSession(self, self.interval_s, det)
