"""NVIDIA Nemotron 3.5 ASR Streaming 0.6B — native cache-aware streaming (FastConformer RNN-T), transformers."""
import numpy as np
import torch
from transformers import AutoModelForRNNT, AutoProcessor

from .base import SR, Engine, GeneratorSession


class NemotronEngine(Engine):
    name = "nemotron"
    title = "Nemotron 3.5 ASR Streaming 0.6B"
    native_streaming = True
    lang = "ko-KR"

    def __init__(self, lookahead: int = 3):
        self.lookahead = lookahead     # 0,1,3,6,13 -> 80/160/320/560/1120 ms

    def load(self, model_dir):
        self.proc = AutoProcessor.from_pretrained(model_dir)
        self.model = AutoModelForRNNT.from_pretrained(model_dir, device_map="cuda").eval()
        self.tokenizer = self.proc.tokenizer
        p = self.proc
        p.set_num_lookahead_tokens(self.lookahead)
        fe = p.feature_extractor
        self.n_first, self.n_chunk = p.num_samples_first_audio_chunk, p.num_samples_per_audio_chunk
        self.hop, self.off = fe.hop_length, fe.n_fft // 2
        self.mel_first, self.mel_step = p.num_mel_frames_first_audio_chunk, p.num_mel_frames_per_audio_chunk
        self.flush_pad = int(SR * (p.streaming_latency_ms / 1000 + 0.4))
        self.streaming_kind = f"네이티브 스트리밍 (cache-aware, lookahead {p.streaming_latency_ms} ms)"
        self.params = {"lookahead_tokens": self.lookahead, "streaming_latency_ms": p.streaming_latency_ms,
                       "chunk_ms": round(1000 * self.mel_step * self.hop / SR), "dtype": str(self.model.dtype), "language": self.lang}

    def _dev(self, x):
        return x.to(self.model.device, dtype=self.model.dtype)

    @torch.inference_mode()
    def transcribe(self, audio):
        inp = self._dev(self.proc(audio, sampling_rate=SR, language=self.lang))
        out = self.model.generate(**inp, return_dict_in_generate=True)
        text = self.proc.decode(out.sequences, skip_special_tokens=True)
        return (text[0] if isinstance(text, list) else text).strip()

    def first_inputs(self, audio):
        inp = self._dev(self.proc(audio, sampling_rate=SR, is_streaming=True, is_first_audio_chunk=True,
                                  language=self.lang, return_tensors="pt"))
        return dict(inp), inp.input_features[:, : self.mel_first, :]

    def chunk_features(self, audio):
        inp = self._dev(self.proc(audio, sampling_rate=SR, is_streaming=True, is_first_audio_chunk=False,
                                  language=self.lang, return_tensors="pt"))
        return inp.input_features

    def new_session(self, det=False):
        return GeneratorSession(self)
