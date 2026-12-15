"""Qwen3-ASR-1.7B (transformers-native "-hf" checkpoint) — offline LLM-based ASR.

Streaming is PSEUDO and follows the algorithm of the official qwen-asr toolkit (streaming_transcribe):
every interval the whole utterance audio is encoded again; from the 3rd decode on, the previous hypothesis
minus its last `rollback` tokens is given back as a forced prefix, so earlier text stays stable and only
the tail is re-generated.
"""
import os
import threading

import numpy as np
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

from .base import SR, Engine, RedecodeSession, collapse_repeats


class QwenEngine(Engine):
    name = "qwen"
    title = "Qwen3-ASR-1.7B"
    native_streaming = False
    supports_terms = True        # context biasing through the system message (see _gen)
    LANG = "Korean"

    def __init__(self, interval_s: float = 1.0, rollback: int = 5, free_decodes: int = 2):
        self.interval_s, self.rollback, self.free_decodes = interval_s, rollback, free_decodes
        # QWEN_FINAL=prefix : the final text continues the last partial (fast final, official streaming behaviour)
        # QWEN_FINAL=full   : the final text is a fresh decode of the whole utterance (offline accuracy, slower final)
        self.final_mode = os.environ.get("QWEN_FINAL", "prefix")
        self.tl = threading.local()
        self.n_guard = 0          # how often the runaway guard fired (visible in /stats via params)
        self.n_echo = 0           # how often the model copied the hint sentence instead of transcribing
        self.lock = threading.Lock()

    def load(self, model_dir):
        self.proc = AutoProcessor.from_pretrained(model_dir)
        self.model = AutoModelForMultimodalLM.from_pretrained(model_dir, device_map="cuda", dtype=torch.bfloat16).eval()
        self.tok = self.proc.tokenizer
        self.streaming_kind = (f"유사 스트리밍 (네이티브 아님: {self.interval_s:g}초마다 누적 오디오 재인코딩 + "
                               f"이전 가설 prefix 고정, 끝 {self.rollback}토큰 롤백 — 공식 qwen-asr 방식)")
        self.params = {"redecode_interval_s": self.interval_s, "rollback_tokens": self.rollback,
                       "free_decodes": self.free_decodes, "final_mode": self.final_mode, "dtype": str(self.model.dtype), "language": self.LANG}

    @torch.inference_mode()
    def _gen(self, audio, prefix="", terms=None):
        msgs = [[{"role": "user", "content": [{"type": "audio", "audio": audio}]},
                 {"role": "assistant", "content": [{"type": "text", "text": f"language {self.LANG}<asr_text>{prefix}"}]}]]
        if terms:
            # Context biasing through the system message (model card: "Vocabulary: a, b."). On Korean FLEURS errors the
            # Korean sentence form below fixed 2/3 test cases where the bare "Vocabulary:" list fixed 1/3 (2026-12-11).
            ctx = "이 음성에는 " + ", ".join(f"'{t}'" for t in terms) + "라는 단어가 나옵니다."
            msgs[0].insert(0, {"role": "system", "content": [{"type": "text", "text": ctx}]})
        inp = self.proc.apply_chat_template(msgs, tokenize=True, return_dict=True, continue_final_message=True,
                                            processor_kwargs={"sampling_rate": SR}, return_tensors="pt").to(self.model.device, self.model.dtype)
        # Length guard: Korean speech gives well under 8 text tokens per second. Without it a forced prefix can
        # send the LLM into a repetition loop that runs to the token limit (seen on 1 of 226 FLEURS sentences).
        # Measured on FLEURS ko (offline hypotheses): median 3.3, max 6.4 text tokens per second of audio.
        total = int(8 * len(audio) / SR) + 24
        n_prefix = len(self.tok.encode(prefix, add_special_tokens=False)) if prefix else 0
        budget = max(16, min(320, total - n_prefix))
        n_in = inp["input_ids"].shape[1]
        with self.lock:
            out = self.model.generate(**inp, max_new_tokens=budget, do_sample=False)
        self.tl.hit = out.shape[1] - n_in >= budget
        new = self.tok.decode(out[0, n_in:], skip_special_tokens=True)
        return (prefix + new).strip()

    @staticmethod
    def _echoes_hint(text):
        return "이 음성에는" in text or "라는 단어가 나옵니다" in text or "Vocabulary:" in text

    def transcribe(self, audio, terms=None):
        text = self._gen(audio, terms=terms)
        if terms and self._echoes_hint(text):
            self.n_echo += 1
            text = self._gen(audio)
        return collapse_repeats(text)

    def new_state(self):
        return {"n": 0, "text": ""}

    def decode(self, audio, state, final):
        prefix = ""
        if final and self.final_mode == "full":
            pass
        elif state["n"] >= self.free_decodes and state["text"]:
            ids = self.tok.encode(state["text"], add_special_tokens=False)
            prefix = self.tok.decode(ids[: max(0, len(ids) - self.rollback)])
            if "�" in prefix:          # cut in the middle of a multi-byte character: drop one more token
                prefix = self.tok.decode(ids[: max(0, len(ids) - self.rollback - 1)]).replace("�", "")
        prev, terms = state["text"], state.get("terms")
        text = self._gen(audio, prefix, terms)
        # Runaway continuation guard: token budget hit, or the hypothesis grew implausibly against the previous one
        # (Granola's whisper check uses the same 1.8x + 80 chars band) -> throw the prefix away and decode afresh.
        if prefix and (getattr(self.tl, "hit", False) or len(text) > 1.8 * len(prev) + 80):
            self.n_guard += 1
            text = self._gen(audio, terms=terms)
        if terms and self._echoes_hint(text):      # quiet/noisy audio: the model copies the hint sentence instead of listening
            self.n_echo += 1
            text = self._gen(audio)
        state["text"] = collapse_repeats(text)
        state["n"] += 1
        return state["text"]

    def new_session(self, det=False):
        return RedecodeSession(self, self.interval_s, det)
