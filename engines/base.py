"""Common engine / streaming-session interface shared by every STT model.

An Engine owns the model weights (loaded once per worker process, shared by all connections).
A Session owns the streaming state of ONE utterance on ONE connection (audio buffer, caches, text so far).

Two session families:
  GeneratorSession  native streaming. The model's own incremental decoder runs in a thread and consumes
                    audio chunk by chunk (Nemotron, Voxtral Realtime). Emitted text is never rewritten.
  RedecodeSession   pseudo streaming. The model is an offline model; every `interval_s` of new audio the
                    utterance so far is decoded again (Whisper, Qwen3-ASR). Partials may be rewritten.
"""
import copy
import threading
import time

import numpy as np
import torch

from .sched import Cancelled

SR = 16000


def collapse_repeats(text: str, min_repeats: int = 3) -> str:
    """Hallucination loops ("야끼리 거 먹을 때 야끼리 거 먹을 때 ...") on noisy audio: collapse any phrase of 1-8 words
    repeated `min_repeats`+ times in a row to a single occurrence."""
    w = text.split()
    i, out = 0, []
    while i < len(w):
        done = False
        for n in range(1, 9):
            seg = w[i:i + n]
            if len(seg) < n:
                break
            k = 1
            while w[i + k * n:i + (k + 1) * n] == seg:
                k += 1
            if k >= min_repeats:
                out += seg; i += k * n; done = True
                break
        if not done:
            out.append(w[i]); i += 1
    return " ".join(out)


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Engine:
    name = "base"
    title = "base"
    native_streaming = False
    streaming_kind = ""          # human readable description of how streaming works
    params = {}
    supports_terms = False       # can take a list of vocabulary hints (keyterms / context biasing)
    sched_aware = False          # decode() takes owner / t_req / latest from the session state (engines/sched.py)

    def load(self, model_dir: str):
        raise NotImplementedError

    def transcribe(self, audio: np.ndarray, terms=None) -> str:
        """Offline: whole utterance in, text out. `terms` (list of str) is only honoured when supports_terms."""
        raise NotImplementedError

    def new_session(self, det: bool = False) -> "Session":
        raise NotImplementedError

    def timed_transcribe(self, audio: np.ndarray, terms=None):
        cuda_sync()
        t = time.perf_counter()
        text = self.transcribe(audio, terms=terms) if (terms and self.supports_terms) else self.transcribe(audio)
        cuda_sync()
        return text, time.perf_counter() - t

    def warmup(self, audio: np.ndarray, n: int = 3):
        for _ in range(n):
            self.transcribe(audio)
        s = self.new_session()
        for i in range(0, len(audio), SR // 4):
            s.feed(audio[i:i + SR // 4])
            s.step()
        s.finish()


class Session:
    """feed() is cheap and never blocks on the GPU. step() returns (text, audio_ms[, stable_chars]) when the partial
    changed; stable_chars (optional) = leading characters of text the engine considers confirmed."""

    def feed(self, pcm: np.ndarray):
        raise NotImplementedError

    def step(self):
        return None

    def finish(self):
        """Flush the remaining audio and return the final text."""
        raise NotImplementedError

    def set_terms(self, terms):
        """Vocabulary hints for this utterance; ignored by engines without supports_terms."""

    def close(self):
        pass


class TokenCollector:
    """transformers streamer: keeps every generated id and decodes the running text."""

    def __init__(self, tokenizer, on_text):
        self.tok, self.on_text, self.ids = tokenizer, on_text, []

    def put(self, value):
        v = value.flatten().tolist() if hasattr(value, "flatten") else list(value)
        if not v:
            return
        self.ids.extend(v)
        self.on_text(self.tok.decode(self.ids, skip_special_tokens=True))

    def end(self):
        pass


class GeneratorSession(Session):
    """Native streaming through transformers' generator-fed `generate` (one thread per utterance).

    The engine supplies:
      n_first      samples needed for the first chunk
      n_chunk      samples per following chunk (includes the STFT window overlap)
      hop, off     start of chunk k = mel_index * hop - off
      mel_first, mel_step   mel frames consumed by the first / each following chunk
      flush_pad    samples of silence appended at the end so the delayed tokens come out
      first_inputs(audio) -> (generate kwargs, first feature tensor) ; chunk_features(audio) -> tensor
    """

    def __init__(self, eng):
        self.e = eng
        # transformers keeps per-generation state as attributes on the model object (stream flags, prompt ids),
        # so two concurrent generate() calls on one object corrupt each other. A shallow copy shares every
        # parameter tensor (no extra memory) but has its own attribute dict -> independent state per session.
        self.model = copy.copy(eng.model)
        self.audio = np.zeros(0, np.float32)
        self.cv = threading.Condition()
        self.finished = False
        self.thread = None
        self.text = ""
        self.text_pos = 0          # samples the model had consumed when `text` was produced
        self.pos = 0
        self.sent = None
        self.error = None
        self.n_real = 0            # samples of real (non padded) audio
        self.wait_s = 0.0          # time the decoder thread spent waiting for audio (not compute)
        self.run_s = 0.0           # wall time of the decoder thread

    def feed(self, pcm):
        with self.cv:
            self.audio = np.concatenate([self.audio, pcm.astype(np.float32, copy=False)])
            self.n_real = len(self.audio)
            self.cv.notify_all()
        if self.thread is None and len(self.audio) >= self.e.n_first:
            self._start()

    def _start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _on_text(self, text):
        self.text, self.text_pos = text, self.pos

    def _gen(self, first_feats):
        e = self.e
        self.pos = e.n_first
        yield first_feats
        mel = e.mel_first
        while True:
            s = mel * e.hop - e.off
            end = s + e.n_chunk
            with self.cv:
                t = time.perf_counter()
                while len(self.audio) <= end and not self.finished:
                    self.cv.wait(0.5)
                self.wait_s += time.perf_counter() - t
                if len(self.audio) <= end:
                    return
                chunk = self.audio[s:end]
            feats = e.chunk_features(chunk)
            self.pos = end
            yield feats
            mel += e.mel_step

    @property
    def compute_s(self):
        """GPU/CPU time this utterance really cost: decoder thread wall time minus time blocked on audio."""
        return max(0.0, self.run_s - self.wait_s)

    def _run(self):
        t0 = time.perf_counter()
        try:
            with self.cv:
                first = self.audio[: self.e.n_first].copy()
            kwargs, feats = self.e.first_inputs(first)
            kwargs["input_features"] = self._gen(feats)
            kwargs["streamer"] = TokenCollector(self.e.tokenizer, self._on_text)
            with torch.inference_mode():
                self.model.generate(**kwargs)
        except Exception as ex:  # surfaced to the client by the worker
            self.error = repr(ex)
        cuda_sync()
        self.run_s = time.perf_counter() - t0

    def step(self):
        if self.text != self.sent and self.text:
            self.sent = self.text
            return self.text, int(1000 * min(self.text_pos, self.n_real) / SR)
        return None

    def finish(self):
        with self.cv:
            pad = self.e.flush_pad + self.e.n_chunk
            need = max(0, self.e.n_first + self.e.n_chunk - len(self.audio))
            self.audio = np.concatenate([self.audio, np.zeros(pad + need, np.float32)])
            self.finished = True
            self.cv.notify_all()
        if self.thread is None:
            self._start()
        self.thread.join()
        cuda_sync()
        if self.error:
            raise RuntimeError(self.error)
        return self.text.strip()

    def close(self):
        with self.cv:
            self.finished = True
            self.cv.notify_all()


class RedecodeSession(Session):
    """Pseudo streaming for offline models: decode the utterance-so-far again every `interval_s`.

    det=True  decode at every interval boundary even if audio arrived faster than real time
              (deterministic; used for accuracy runs where audio is sent as fast as possible).
    det=False decode whatever has arrived (real-time behaviour: skips ahead when the GPU is behind).
    """

    def __init__(self, eng, interval_s: float, det: bool = False):
        self.e, self.det = eng, det
        self.step_n = int(interval_s * SR)
        self.audio = np.zeros(0, np.float32)
        self.lock = threading.Lock()
        self.done_n = 0
        self.state = eng.new_state()
        self.prev = ""             # previous hypothesis
        self.stable = 0            # chars of the current hypothesis confirmed by LocalAgreement (see _agree)
        self.words = None          # after finish(): the final's timed words, if the engine times them

    def set_terms(self, terms):
        self.state["terms"] = list(terms) if terms else None

    @staticmethod
    def _agree(a: str, b: str) -> int:
        """LocalAgreement-2 (Granola's whisper partials, whisper_streaming): text that two consecutive re-decodes
        agree on is shown as confirmed; only the disagreeing tail is tentative. Cut back to a word boundary."""
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        if n < len(b):
            k = b.rfind(" ", 0, n)
            n = k + 1 if k >= 0 else 0
        return n

    def feed(self, pcm):
        with self.lock:
            self.audio = np.concatenate([self.audio, pcm.astype(np.float32, copy=False)])

    def _latest(self):
        with self.lock:
            return self.audio

    def step(self):
        t_req = time.perf_counter()
        ctl = getattr(self.e, "interval_ctl", None)        # adaptive partial interval (STT_SCHED=adapt)
        step_n = int(ctl.interval() * SR) if ctl is not None and not self.det else self.step_n
        with self.lock:
            n = len(self.audio)
            if n - self.done_n < step_n:
                return None
            upto = self.done_n + step_n if self.det else n
            audio = self.audio[:upto]
        if self.e.sched_aware:
            self.state.update(owner=self, t_req=t_req, latest=None if self.det else self._latest)
        try:
            text = self.e.decode(audio, self.state, final=False)
        except Cancelled:                                  # the gate dropped it: the utterance ended or a newer one
            return None
        upto = self.state.pop("used_n", upto)              # a fresh partial decoded the audio that arrived meanwhile
        self.done_n = upto
        keep = self.stable if text.startswith(self.prev[:self.stable]) else 0   # confirmed text only moves forward
        self.stable = max(keep, self._agree(self.prev, text))
        self.prev = text
        return text, int(1000 * upto / SR), self.stable

    def end_requested(self) -> int:
        """The utterance ended (or its connection closed), before the final is asked for: the engine may drop this
        session's waiting partial (returns how many), and the final's request time starts now."""
        self.t_end = time.perf_counter()
        cancel = getattr(self.e, "cancel_partials", None)
        return cancel(self) if cancel else 0

    def finish(self):
        with self.lock:
            audio = self.audio
        if len(audio) < SR // 10:
            return ""
        if self.e.sched_aware:
            self.state.update(owner=self, t_req=getattr(self, "t_end", None), latest=None)
        text = self.e.decode(audio, self.state, final=True).strip()
        self.words = self.state.pop("words", None)
        return text
