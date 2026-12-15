"""Nemotron 3.5 ASR Streaming 0.6B through NVIDIA NeMo's own cache-aware RNNT streaming pipeline (nemo-toolkit 3.0).

Same weights as engines/nemotron.py (the .nemo checkpoint instead of the transformers conversion), different runtime:
  * transformers engine: one generate() thread per stream, no batching across streams.
  * this engine: ONE shared stepper thread. Every 320 ms chunk the frames of all active streams are run as a single
    batch through the encoder (NeMo CacheAwareRNNTPipeline: continuous batching, per-stream cache slots), which is how
    NVIDIA serves many concurrent streams. Accuracy should match; the point is the concurrency/latency curve.
Config: engines/nemo_cache_aware_rnnt.yaml (NeMo's reference config with a few overrides).
"""
import glob
import os
import re
import threading
import time

import numpy as np
import torch
from omegaconf import OmegaConf

from .base import SR, Engine, Session, cuda_sync

HERE = os.path.dirname(os.path.abspath(__file__))
LANG_TAG = re.compile(r"\s*<[a-z]{2,3}-[A-Z]{2}>")      # language tag the prompt model emits after the sentence


class NemotronNemoEngine(Engine):
    name = "nemotron_nemo"
    title = "Nemotron 3.5 ASR Streaming 0.6B (NeMo 런타임)"
    native_streaming = True
    lang = "ko-KR"

    def __init__(self, lookahead: int = 3, batch_size: int = 32, num_slots: int = 64, flush_s: float = 0.4):
        self.lookahead, self.batch_size, self.num_slots, self.flush_s = lookahead, batch_size, num_slots, flush_s
        self.sessions = []                      # live NemoSession objects
        self.cv = threading.Condition()
        self.next_id = 0
        self.steps = 0

    def load(self, model_dir):
        from nemo.collections.asr.inference.factory.cache_aware_pipeline_builder import CacheAwarePipelineBuilder
        from nemo.collections.asr.inference.streaming.framing.request import Frame
        from nemo.collections.asr.inference.streaming.framing.request_options import ASRRequestOptions
        from nemo.utils import logging as nlog
        nlog.setLevel(30)
        self.Frame, self.Options = Frame, ASRRequestOptions
        paths = sorted(glob.glob(os.path.join(model_dir, "*.nemo")))
        if not paths:
            raise FileNotFoundError(f"no .nemo checkpoint in {model_dir}")
        cfg = OmegaConf.load(os.path.join(HERE, "nemo_cache_aware_rnnt.yaml"))
        cfg.asr.model_name = paths[0]
        cfg.asr.device = os.environ.get("NEMO_DEVICE", "cuda")        # NEMO_DEVICE=cpu: logic test without a GPU
        if cfg.asr.device == "cpu":
            cfg.asr.compute_dtype = "float32"
        cfg.streaming.att_context_size = [56, self.lookahead]
        cfg.streaming.batch_size, cfg.streaming.num_slots = self.batch_size, self.num_slots
        torch.set_float32_matmul_precision(cfg.matmul_precision)
        self.pipe = CacheAwarePipelineBuilder.build(cfg)
        self.pipe.open_session()
        self.pipe._resolve_prompt_index(self.lang)          # fail early if the locale is not in the prompt dictionary
        self._patch_prompt()
        self.frame_n = int(round(self.pipe.chunk_size_in_secs * SR))
        self.sep = self.pipe.get_sep()
        self.flush_pad = int(SR * self.flush_s) + self.frame_n * (1 + self.lookahead // 4)
        self.streaming_kind = (f"네이티브 스트리밍 (NeMo cache-aware, chunk {self.pipe.chunk_size_in_secs*1000:.0f} ms, "
                               f"전 스트림 공유 배치 ≤{self.batch_size})")
        self.params = {"lookahead_frames": self.lookahead, "att_context_size": [56, self.lookahead],
                       "chunk_ms": round(1000 * self.pipe.chunk_size_in_secs), "batch_size": self.batch_size,
                       "num_slots": self.num_slots, "dtype": str(cfg.asr.compute_dtype), "language": self.lang,
                       "flush_pad_ms": round(1000 * self.flush_pad / SR), "nemo_checkpoint": os.path.basename(paths[0])}
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _patch_prompt(self):
        """nemo-toolkit 3.0.0 bug/limitation: CacheAwareRNNTInferenceWrapper.execute_step feeds the raw encoder output to
        the RNNT decoder and ignores `prompt_vectors`, so the language-ID projection (`prompt_kernel`) of the
        Nemotron 3.5 prompt model is skipped and every frame decodes to blank (verified: NeMo's own pipeline.run() returns
        "" for ko-KR and en-US). The official example (speech_to_text_cache_aware_streaming_infer.py) instead calls
        model.set_inference_prompt(lang) and conformer_stream_step(), which applies model._apply_prompt_to_encoded().
        We do the same by wrapping the encoder's cache_aware_stream_step; all streams of this worker use one language."""
        m = self.pipe.asr_model.asr_model
        m.set_inference_prompt(self.lang)
        orig = m.encoder.cache_aware_stream_step

        def with_prompt(*a, **kw):
            enc, enc_len, c1, c2, c3 = orig(*a, **kw)
            return m._apply_prompt_to_encoded(enc), enc_len, c1, c2, c3
        m.encoder.cache_aware_stream_step = with_prompt
        if hasattr(m.decoding, "set_strip_lang_tags"):      # the model appends "<ko-KR>" after the final punctuation
            m.decoding.set_strip_lang_tags(True)

    # ----- shared stepper ------------------------------------------------------------------------------------
    def _register(self, s):
        with self.cv:
            s.sid = self.next_id
            self.next_id += 1
            self.sessions.append(s)

    def _loop(self):
        while True:
            with self.cv:
                ready = [s for s in self.sessions if s._ready()]
                while not ready:
                    self.cv.wait(0.5)
                    ready = [s for s in self.sessions if s._ready()]
                batch = ready[: self.batch_size]
                frames = [s._take_frame(self.Frame, self.Options) for s in batch]
                for s in batch:
                    if s.last_sent:
                        self.sessions.remove(s)
            t = time.perf_counter()
            try:
                with torch.inference_mode():
                    outs = self.pipe.transcribe_step(frames)
                cuda_sync()
                err = None
            except Exception as ex:          # surfaced to the clients of this batch
                outs, err = [None] * len(frames), repr(ex)
            dt = (time.perf_counter() - t) / len(frames)
            for s, f, o in zip(batch, frames, outs):
                s._apply(o, f, dt, err)
            self.steps += 1

    # ----- Engine API ---------------------------------------------------------------------------------------
    @torch.inference_mode()
    def transcribe(self, audio, terms=None):
        s = self.new_session()
        s.feed(np.asarray(audio, np.float32))
        return s.finish()

    def new_session(self, det=False):
        s = NemoSession(self)
        self._register(s)
        return s


class NemoSession(Session):
    def __init__(self, e: NemotronNemoEngine):
        self.e = e
        self.sid = -1
        self.audio = np.zeros(0, np.float32)
        self.n_real = 0
        self.pos = 0                 # samples handed to the pipeline so far
        self.end_n = None            # total length (incl. flush padding) once finish() was called
        self.first_sent, self.last_sent = False, False
        self.done = threading.Event()
        self.finals, self.partial, self.text, self.text_pos, self.sent = "", "", "", 0, None
        self.compute_s = 0.0
        self.error = None

    # called by the stepper under e.cv
    def _ready(self):
        if self.last_sent:
            return False
        if self.end_n is not None:
            return self.pos < self.end_n
        return len(self.audio) - self.pos >= self.e.frame_n

    def _take_frame(self, Frame, Options):
        n = self.e.frame_n
        chunk = self.audio[self.pos: self.pos + n]
        valid = len(chunk)
        if valid < n:
            chunk = np.concatenate([chunk, np.zeros(n - valid, np.float32)])
        is_last = self.end_n is not None and self.pos + n >= self.end_n
        f = Frame(samples=torch.from_numpy(np.ascontiguousarray(chunk)), stream_id=self.sid, is_first=not self.first_sent,
                  is_last=is_last, length=max(1, valid),
                  options=Options(language_code=self.e.lang) if not self.first_sent else None)
        self.first_sent, self.last_sent = True, is_last
        self.frame_end = self.pos + valid
        self.pos += n
        return f

    def _apply(self, out, frame, dt, err):
        self.compute_s += dt
        if err:
            self.error = err
        elif out is not None:
            if out.final_transcript:
                self.finals += out.final_transcript
            self.partial = out.partial_transcript
            t = (self.finals + self.e.sep + self.partial) if (self.finals and self.partial) else (self.finals + self.partial)
            self.text, self.text_pos = " ".join(LANG_TAG.sub("", t).split()), self.frame_end
        if frame.is_last:
            self.done.set()

    # Session API
    def feed(self, pcm):
        with self.e.cv:
            self.audio = np.concatenate([self.audio, pcm.astype(np.float32, copy=False)])
            self.n_real = len(self.audio)
            self.e.cv.notify_all()

    def step(self):
        if self.text != self.sent and self.text:
            self.sent = self.text
            return self.text, int(1000 * min(self.text_pos, self.n_real) / SR)
        return None

    def finish(self):
        with self.e.cv:
            if len(self.audio) < SR // 10 and not self.first_sent:      # nothing worth decoding: never opened a stream
                self.end_n = 0
                if self in self.e.sessions:
                    self.e.sessions.remove(self)
                return ""
            self.audio = np.concatenate([self.audio, np.zeros(self.e.flush_pad, np.float32)])
            self.end_n = len(self.audio)
            self.e.cv.notify_all()
        if not self.done.wait(timeout=120):
            raise RuntimeError("nemo stepper did not finish the stream in 120 s")
        if self.error:
            raise RuntimeError(self.error)
        return self.text.strip()

    def close(self):
        """Abort: if a stream was opened in the pipeline, let one silent last frame through so its slot is freed."""
        with self.e.cv:
            if self.last_sent or self.end_n is not None:
                return
            if not self.first_sent:
                if self in self.e.sessions:
                    self.e.sessions.remove(self)
                return
            self.audio = self.audio[: self.pos]
            self.audio = np.concatenate([self.audio, np.zeros(self.e.frame_n, np.float32)])
            self.end_n = len(self.audio)
            self.e.cv.notify_all()
