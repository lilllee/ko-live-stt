"""Per-call timing of a model behind a lock or an engines/sched.Gate (torch-free). One record per call:
  {"t": unix time at the end, "kind": "partial" | "final" | "offline", "audio_s": .., "wait_ms": time waiting for the
   lock (the queue in front of the GPU), "run_ms": time holding it[, "cancelled": True (dropped before it ran)]}
plus whatever the engine adds (phase times such as pre_ms / xfer_ms / post_ms).
The worker serves the records at GET /calls so load tests can separate partial re-decodes from finals."""
import collections
import contextlib
import threading
import time

from .sched import Cancelled


class CallLog:
    def __init__(self, maxlen: int = 200000):
        self.calls = collections.deque(maxlen=maxlen)
        self.mu = threading.Lock()

    @contextlib.contextmanager
    def span(self, lock, rec: dict):
        """Hold `lock` (a lock or a Gate slot) for the body; puts wait_ms / run_ms into rec, or cancelled=True with
        run_ms 0 when the gate dropped the call before it ran (Cancelled is re-raised). The caller add()s rec."""
        t0 = time.perf_counter()
        entered = False
        try:
            with lock as got:            # a Gate slot gives its ticket (engines/sched.py)
                t1 = time.perf_counter()
                entered = True
                rec["wait_ms"] = round(1000 * (t1 - t0), 1)
                try:
                    yield got
                finally:
                    rec["run_ms"] = round(1000 * (time.perf_counter() - t1), 1)
        except Cancelled:
            if not entered:
                rec.update(wait_ms=round(1000 * (time.perf_counter() - t0), 1), run_ms=0.0, cancelled=True)
            raise

    def add(self, rec: dict):
        rec.setdefault("t", round(time.time(), 3))
        with self.mu:
            self.calls.append(rec)

    @contextlib.contextmanager
    def timed(self, lock, kind: str, audio_s: float):
        rec = {"kind": kind, "audio_s": round(audio_s, 3)}
        try:
            with self.span(lock, rec):
                yield
        finally:
            self.add(rec)

    def take(self, reset: bool = False) -> list:
        with self.mu:
            out = list(self.calls)
            if reset:
                self.calls.clear()
        return out
