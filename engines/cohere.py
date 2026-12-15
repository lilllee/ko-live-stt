"""Cohere Transcribe 2.0 (cohere_asr_v2, transformers >= 5.27) — offline FastConformer encoder + Transformer decoder.

No native streaming (model card: "No native streaming"); streaming here is PSEUDO like Whisper: the utterance so far is
re-decoded every interval. Audio over 35 s is chunked by the processor itself (one generate row per chunk).
A final also times its words (model card "Word timestamps": the same encoder pass, ~1 % more time on GB10), which the
gateway uses to split the final by speaker without re-transcribing anything.

STT_SCHED (engines/sched.py; unset or empty = DEFAULT_SCHED "fresh") picks how calls queue for the GPU: "base" one plain lock (arrival order up to the OS);
"prio" finals first; "fresh" also drops a partial still waiting when its utterance ends and lets a waiting partial
decode the audio that arrived meanwhile; "adapt" also lengthens the partial interval under overload. Every call is
recorded with its phases: pre_ms (features, CPU) and xfer_ms (to the GPU) before the lock, gen_ms inside it, post_ms
(text, word times) after it; pre_in_ms when a fresh partial re-made its features inside the lock; req_ms = from the
request (the step / the `end`) to getting the GPU.
STT_PBATCH (off by default; needs a gate) batches partials: see engines/sched.py. The leader's record carries batch
(members), pad (padding ratio), batch_audio_s, pre_in_ms (features of all members, inside the lock) and post_in_ms
(their texts, inside the lock); each rider's record has rider=True and batch, and its run_ms is the time it waited for
the leader's call.
"""
import os
import threading
import time

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from .base import SR, Engine, RedecodeSession, collapse_repeats
from .calls import CallLog
from .sched import DEFAULT_SCHED, SCHED_MODES, Cancelled, Gate, IntervalCtl, parse_batch
from .word_times import token_times


class CohereEngine(Engine):
    name = "cohere"
    title = "Cohere Transcribe 2.0 (2B)"
    native_streaming = False
    sched_aware = True

    def __init__(self, interval_s: float = 1.0, transcript_mode: str = "verbatim", sched: str = None):
        self.interval_s, self.transcript_mode = interval_s, transcript_mode
        self.sched = sched or os.environ.get("STT_SCHED") or DEFAULT_SCHED
        if self.sched not in SCHED_MODES:
            raise ValueError(f"STT_SCHED={self.sched!r}: one of {SCHED_MODES}")
        self.lock = threading.Lock()
        self.batch_spec = os.environ.get("STT_PBATCH", "")
        self.batch = parse_batch(self.batch_spec)
        if self.batch is not None and self.sched == "base":
            raise ValueError("STT_PBATCH needs a gate: STT_SCHED prio / fresh / adapt")
        self.gate = None if self.sched == "base" else Gate(batch=self.batch)
        self.fresh = self.sched in ("fresh", "adapt")
        self.interval_ctl = IntervalCtl() if self.sched == "adapt" else None
        self.calls = CallLog()       # every generate(): kind, queue wait for the lock, run time (GET /calls)

    def load(self, model_dir):
        self.proc = AutoProcessor.from_pretrained(model_dir)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda").eval()
        self.model.generation_config.max_length = None      # we pass max_new_tokens; avoids a warning on every call
        self.streaming_kind = f"유사 스트리밍 (네이티브 아님: {self.interval_s:g}초마다 발화 전체 재인식)"
        self.params = {"redecode_interval_s": self.interval_s, "dtype": str(self.model.dtype), "language": "ko",
                       "transcript_mode": self.transcript_mode, "sched": self.sched, "pbatch": self.batch_param()}

    def batch_param(self):
        """STT_PBATCH as given when it turns batching on, else None (what /info reports)."""
        return self.batch_spec if self.batch is not None else None

    def _features(self, audio):
        inp = self.proc.apply_transcription_request(np.asarray(audio, np.float32), language="ko",
                                                    transcript_mode=self.transcript_mode, return_tensors="pt")
        return inp, inp.pop("audio_chunk_index", None)

    def _features_many(self, audios):
        inp = self.proc.apply_transcription_request([np.asarray(a, np.float32) for a in audios], language="ko",
                                                    transcript_mode=self.transcript_mode, return_tensors="pt")
        return inp, inp.pop("audio_chunk_index", None)

    def _slot(self, kind, owner, n=0, payload=None):
        if self.gate is None:
            return self.lock
        return self.gate.slot("partial" if kind == "partial" else "final", owner, n, payload)

    def _run_batch(self, audio, latest, riders, rec, state):
        """Leader of a partial batch (holds the gate): one generate for itself and its riders; each rider gets
        (text, samples decoded, batch size) or the error. Returns the leader's text."""
        try:
            t = time.perf_counter()
            auds = []
            for a, lt in [(audio, latest)] + [r.payload for r in riders]:
                newer = lt() if lt is not None else None           # fresh: the audio that arrived meanwhile too
                auds.append(newer if newer is not None and len(newer) >= len(a) else a)
            inp, idx = self._features_many(auds)
            inp = inp.to(self.model.device, dtype=self.model.dtype)
            rec["pre_in_ms"] = round(1000 * (time.perf_counter() - t), 1)
            lens = [len(a) for a in auds]
            rec.update(batch=len(auds), pad=round(1 - sum(lens) / (len(lens) * max(lens)), 4),
                       batch_audio_s=[round(x / SR, 3) for x in lens], audio_s=round(lens[0] / SR, 3))
            if lens[0] != len(audio):
                rec["fresh_s"] = round((lens[0] - len(audio)) / SR, 3)
            t = time.perf_counter()
            out = self.model.generate(**inp, max_new_tokens=448)
            rec["gen_ms"] = round(1000 * (time.perf_counter() - t), 1)
            if lens[0] != len(audio):
                state["used_n"] = lens[0]                           # only once the call went through
            t = time.perf_counter()
            texts = self.proc.decode(out, skip_special_tokens=True, audio_chunk_index=idx)
            if len(texts) != len(auds):
                raise RuntimeError(f"batch of {len(auds)} decoded into {len(texts)} texts")
            texts = [collapse_repeats(x.strip()) for x in texts]
            rec["post_in_ms"], rec["post_ms"] = round(1000 * (time.perf_counter() - t), 1), 0.0
            for r, text, n in zip(riders, texts[1:], lens[1:]):
                r.result = (text, n, len(auds))
            return texts[0]
        except Exception as ex:
            for r in riders:                 # each rider raises its own error (tracebacks are per thread)
                if r.result is None:
                    r.error = RuntimeError(f"batch leader failed: {ex!r}")
                    r.error.__cause__ = ex
            raise
        finally:
            for r in riders:
                if r.result is None and r.error is None:
                    r.error = RuntimeError("batch leader stopped")
                r.done.set()

    def cancel_partials(self, owner) -> int:
        """The owner's utterance ended: drop its waiting partial ("fresh" / "adapt"; otherwise nothing changes)."""
        return self.gate.cancel(owner) if self.fresh else 0

    @torch.inference_mode()
    def transcribe(self, audio, terms=None, words=False, kind="offline", state=None):
        """Text, or (text, words) with words=True: one [token, start_ms, end_ms] per whitespace token of the text
        (engines/word_times.py), None when the words could not be timed. `kind` labels the call in self.calls.
        state (from a session): owner (whose partials the gate may drop), t_req (perf_counter of the request),
        latest (callable -> the utterance's audio now; a fresh partial decodes it and sets state["used_n"]).
        Raises engines.sched.Cancelled when the gate dropped the partial."""
        state = {} if state is None else state
        owner, t_req = state.get("owner"), state.pop("t_req", None)
        latest = state.get("latest") if self.fresh and kind == "partial" else None
        rec = {"kind": kind, "audio_s": round(len(audio) / SR, 3), "sched": self.sched}
        change = None
        try:
            t = time.perf_counter()
            inp, idx = self._features(audio)
            rec["pre_ms"] = round(1000 * (time.perf_counter() - t), 1)
            t = time.perf_counter()
            inp = inp.to(self.model.device, dtype=self.model.dtype)
            rec["xfer_ms"] = round(1000 * (time.perf_counter() - t), 1)
            with self.calls.span(self._slot(kind, owner, len(audio), (audio, latest)), rec) as tk:
                t = time.perf_counter()
                if t_req is not None:
                    rec["req_ms"] = round(1000 * (t - t_req), 1)
                if self.interval_ctl is not None and kind == "partial":    # every partial, batched ones too
                    change = self.interval_ctl.observe(rec["wait_ms"])
                if getattr(tk, "taken", False):          # rider: another partial's call decodes this one too
                    tk.done.wait()
                    if tk.error is not None:
                        raise tk.error
                    text, used, n_batch = tk.result
                    rec.update(rider=True, batch=n_batch, audio_s=round(used / SR, 3))
                    if used != len(audio):
                        state["used_n"] = used
                    return text
                riders = self.gate.gather(tk) if self.batch is not None and kind == "partial" else []
                if getattr(tk, "yield_s", 0):
                    rec["yield_ms"] = round(1000 * tk.yield_s, 1)  # gave the gate to finals meanwhile
                if riders is None:                        # dropped while giving way to a final: gate not held
                    rec["cancelled"] = True
                    raise Cancelled()
                if riders:
                    return self._run_batch(audio, latest, riders, rec, state)
                used = None
                if latest is not None:
                    newer = latest()
                    if len(newer) - len(audio) >= SR // 10:      # >= 0.1 s arrived while waiting: decode that too
                        inp, idx = self._features(newer)
                        inp = inp.to(self.model.device, dtype=self.model.dtype)
                        rec["pre_in_ms"] = round(1000 * (time.perf_counter() - t), 1)
                        rec["fresh_s"] = round((len(newer) - len(audio)) / SR, 3)
                        rec["audio_s"] = round(len(newer) / SR, 3)
                        audio, used = newer, len(newer)
                t = time.perf_counter()
                out = self.model.generate(**inp, max_new_tokens=448, return_alignment_logits=words)
                rec["gen_ms"] = round(1000 * (time.perf_counter() - t), 1)
                if used is not None:
                    state["used_n"] = used                         # only once the call went through
            t = time.perf_counter()
            seqs = out.sequences if words else out
            texts = self.proc.decode(seqs, skip_special_tokens=True, audio_chunk_index=idx)
            raw = " ".join(x.strip() for x in texts).strip()
            text = collapse_repeats(raw)
            if not words:
                rec["post_ms"] = round(1000 * (time.perf_counter() - t), 1)
                return text
            timed = None
            if text.split() == raw.split():           # collapsed repeats: the timed words no longer match the text
                try:
                    rows = self.proc.decode(seqs, skip_special_tokens=True)
                    al = self.proc.align_word_timestamps(rows, out.alignment_logits, inp["attention_mask"],
                                                         language="ko", audio_chunk_index=idx)
                    timed = token_times(text, al[0]["chunks"])
                except Exception as ex:                 # timing is optional: the final text is what matters
                    print(f"[cohere] word timestamps failed: {ex!r}", flush=True)
            rec["post_ms"] = round(1000 * (time.perf_counter() - t), 1)
            return text, timed
        finally:
            self.calls.add(rec)
            if change:
                self.calls.add({"kind": "interval", **change})

    def new_state(self):
        return {}

    def decode(self, audio, state, final):
        if not final:
            return self.transcribe(audio, kind="partial", state=state)
        text, state["words"] = self.transcribe(audio, words=True, kind="final", state=state)
        return text

    def new_session(self, det=False):
        return RedecodeSession(self, self.interval_s, det)
