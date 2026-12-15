"""Mistral Voxtral Mini 4B Realtime 2602 — native streaming (causal encoder + LLM, 80 ms/token), transformers."""
import numpy as np
import torch
from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration

from .base import SR, Engine, GeneratorSession


class VoxtralEngine(Engine):
    name = "voxtral"
    title = "Voxtral Mini 4B Realtime 2602"
    native_streaming = True

    def load(self, model_dir):
        self.proc = AutoProcessor.from_pretrained(model_dir)
        self.model = VoxtralRealtimeForConditionalGeneration.from_pretrained(model_dir, device_map="cuda", dtype=torch.bfloat16).eval()
        self.tokenizer = self.proc.tokenizer
        p = self.proc
        fe = p.feature_extractor
        self.n_first, self.n_chunk = p.num_samples_first_audio_chunk, p.num_samples_per_audio_chunk
        self.hop, self.off = fe.hop_length, fe.win_length // 2
        self.mel_first, self.mel_step = p.num_mel_frames_first_audio_chunk, p.audio_length_per_tok
        self.flush_pad = p.num_right_pad_tokens * p.raw_audio_length_per_tok
        delay_ms = round(1000 * p.num_delay_tokens * p.raw_audio_length_per_tok / SR)
        self.streaming_kind = f"네이티브 스트리밍 (transcription delay {delay_ms} ms, 80 ms/토큰)"
        self.params = {"transcription_delay_ms": delay_ms, "chunk_ms": round(1000 * self.mel_step * self.hop / SR),
                       "dtype": str(self.model.dtype), "language": "auto (모델에 언어 지정 옵션 없음)"}

    def _dev(self, x):
        return x.to(self.model.device, dtype=self.model.dtype)

    @torch.inference_mode()
    def transcribe(self, audio):
        inp = self._dev(self.proc(audio, return_tensors="pt"))
        out = self.model.generate(**inp)
        return self.proc.batch_decode(out, skip_special_tokens=True)[0].strip()

    def first_inputs(self, audio):
        inp = self._dev(self.proc(audio, is_streaming=True, is_first_audio_chunk=True, return_tensors="pt"))
        return {"input_ids": inp.input_ids, "num_delay_tokens": inp.num_delay_tokens}, inp.input_features

    def chunk_features(self, audio):
        return self._dev(self.proc(audio, is_streaming=True, is_first_audio_chunk=False, return_tensors="pt")).input_features

    def new_session(self, det=False):
        return GeneratorSession(self)
