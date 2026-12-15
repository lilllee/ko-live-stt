"""Final-first scheduling of model calls (torch-free), behind STT_SCHED (see SCHED_MODES; default DEFAULT_SCHED = "fresh",
STT_SCHED=base brings back the plain lock of before phase 3).

Gate: one model call at a time, like the plain threading.Lock it replaces, but the waiting order is chosen: waiting
finals (and offline calls) run first in arrival order, then waiting partials in arrival order. A running call is never
interrupted. Partials are dropped instead of run when they are stale:
  - a newer partial of the same owner (one utterance's session) replaces the one still waiting;
  - cancel(owner) when the utterance ends (or its connection closes) wakes its waiting partial with Cancelled and
    refuses the owner's later partials, so nobody waits for a result that will never be shown.
Batching (STT_PBATCH, phase 3 task 3; off by default): the partial that gets the gate takes other owners' waiting
partials along in one model call (riders: their acquire() returns the taken ticket instead of the gate, and their text
comes from the leader). Up to `max` per call, only partials of the same length bucket, optionally waiting `wait` ms
for more; a final arriving stops that wait and runs first. Finals are never batched.
IntervalCtl: the partial re-decode interval steps up 1.0 -> 1.5 -> 2.5 s while the smoothed wait of partials stays high,
and back down one level after the wait has stayed low for `hold_s`.
"""
import contextlib
import math
import threading
import time
import weakref
from typing import NamedTuple, Optional

# cumulative conditions of the phase-3 load test, in measuring order
SCHED_MODES = ("base", "prio", "fresh", "adapt")
# operating default since phase 3 (approved 2026-12-14): shortest final tail at the same accuracy (phase-3 report, 3)
DEFAULT_SCHED = "fresh"


class Cancelled(Exception):
    """A waiting partial was dropped: a newer one replaced it, or its utterance ended."""


class BatchCfg(NamedTuple):
    max_n: int                       # partials per model call (>= 2)
    wait_s: float                    # extra wait for more partials once the gate is held
    bounds: Optional[tuple]          # length-bucket upper bounds in seconds; None = one bucket


def parse_batch(spec) -> Optional[BatchCfg]:
    """STT_PBATCH: "max=4,wait=10,buckets=2/4/8/12/15" (wait in ms, buckets: upper bounds in s, ascending). Empty /
    unset / max=1: no batching."""
    if not spec:
        return None
    kv = {}
    for part in spec.split(","):
        k, _, v = part.partition("=")
        if k not in ("max", "wait", "buckets") or not v:
            raise ValueError(f"STT_PBATCH: bad item {part!r}")
        kv[k] = v
    max_n, wait_ms = int(kv.get("max", "1")), float(kv.get("wait", "0"))
    bounds = tuple(float(x) for x in kv["buckets"].split("/")) if "buckets" in kv else None
    if max_n < 1 or not 0 <= wait_ms <= 1000 or (bounds and list(bounds) != sorted(set(bounds))):
        raise ValueError(f"STT_PBATCH: bad value in {spec!r}")
    return BatchCfg(max_n, wait_ms / 1000, bounds) if max_n > 1 else None


def bucket(n: int, bounds, sr: int = 16000) -> int:
    """Index of the first upper bound >= n samples (len(bounds) above the last); 0 without buckets."""
    if not bounds:
        return 0
    s = n / sr
    return next((i for i, b in enumerate(bounds) if s <= b), len(bounds))


class _Ticket:
    __slots__ = ("kind", "owner", "cancelled", "n", "payload", "taken", "lost", "done", "result", "error", "yield_s")

    def __init__(self, kind, owner, n=0, payload=None):
        self.kind, self.owner, self.cancelled, self.n, self.payload = kind, owner, False, n, payload
        self.taken = False           # a leader took it into its batch: no gate for it, the result comes in done
        self.lost = False            # a leader dropped while it gave way to a final: the gate is not held
        self.done, self.result, self.error = None, None, None
        self.yield_s = 0.0           # a leader's time given away to finals (it did not hold the gate meanwhile)


class Gate:
    def __init__(self, batch: Optional[BatchCfg] = None):
        self._cv = threading.Condition()
        self._busy = False
        self._queue = []                       # waiting tickets in arrival order
        self._blocked = weakref.WeakSet()      # owners whose partials are refused (utterance ended)
        self.batch = batch

    def waiting(self) -> int:
        with self._cv:
            return sum(not (t.cancelled or t.taken) for t in self._queue)

    def _live(self):
        return [t for t in self._queue if not (t.cancelled or t.taken)]

    def _head(self):
        live = self._live()
        for t in live:
            if t.kind != "partial":
                return t
        return live[0] if live else None

    def _drop_partials(self, owner) -> int:
        n = 0
        for t in self._live():
            if t.kind == "partial" and t.owner is owner:
                t.cancelled, n = True, n + 1
        if n:
            self._cv.notify_all()
        return n

    def _wait_turn(self, t):
        while not (t.cancelled or t.taken) and (self._busy or self._head() is not t):
            self._cv.wait()

    def acquire(self, kind: str, owner=None, n: int = 0, payload=None) -> _Ticket:
        """Waits for the gate and returns the ticket; a ticket with .taken set came back WITHOUT the gate: a leader
        took it into its batch and will set .result / .error and then .done."""
        with self._cv:
            if kind == "partial" and owner is not None:
                if owner in self._blocked:
                    raise Cancelled()
                self._drop_partials(owner)
            t = _Ticket(kind, owner, n, payload)
            self._queue.append(t)
            if self.batch is not None and self.batch.wait_s > 0:
                self._cv.notify_all()            # a leader waiting for riders looks at every arrival
            try:
                self._wait_turn(t)
            finally:
                self._queue.remove(t)
                if t.cancelled or t.taken or self._busy:  # left without the gate (dropped / taken / interrupted)
                    self._cv.notify_all()
            if t.cancelled:
                raise Cancelled()
            if not t.taken:
                self._busy = True
            return t

    def gather(self, lead: _Ticket):
        """The leader (a partial holding the gate) takes other owners' waiting partials of its length bucket, up to
        batch.max_n in all, waiting up to batch.wait_s for more. A final arriving during that wait gets the gate
        first; the leader then waits its turn again (ahead of the other partials) and takes what is waiting then.
        Returns the riders (taken; each needs .result / .error and .done.set()), or None when the leader itself was
        dropped meanwhile (its utterance ended): the gate is then NOT held."""
        cfg = self.batch
        if cfg is None or lead.kind != "partial":
            return []
        with self._cv:
            deadline = time.monotonic() + cfg.wait_s
            while True:
                b = bucket(lead.n, cfg.bounds)
                riders = [t for t in self._live() if t.kind == "partial" and t.owner is not lead.owner
                          and bucket(t.n, cfg.bounds) == b][:cfg.max_n - 1]
                left = deadline - time.monotonic()
                if len(riders) >= cfg.max_n - 1 or left <= 0 or lead.owner in self._blocked:
                    break                    # full, waited long enough, or the leader's utterance ended
                if any(t.kind != "partial" for t in self._live()):
                    # a final is waiting: it runs first; the leader keeps its place among the partials
                    lead.lost = True         # not holding the gate from here until it gets it back
                    self._busy = False
                    self._queue.insert(0, lead)
                    self._cv.notify_all()
                    t_gave = time.monotonic()
                    try:
                        self._wait_turn(lead)
                    finally:
                        self._queue.remove(lead)
                        lead.yield_s += time.monotonic() - t_gave
                    if lead.cancelled:
                        self._cv.notify_all()
                        return None
                    self._busy, lead.lost = True, False
                    deadline = 0.0           # no more waiting: take what is there now
                    continue
                self._cv.wait(left)
            for t in riders:
                t.taken, t.done = True, threading.Event()
            if riders:
                self._cv.notify_all()
            return riders

    def release(self):
        with self._cv:
            self._busy = False
            self._cv.notify_all()

    @contextlib.contextmanager
    def slot(self, kind: str, owner=None, n: int = 0, payload=None):
        t = self.acquire(kind, owner, n, payload)
        try:
            yield t
        finally:
            if not (t.taken or t.lost):
                self.release()

    def cancel(self, owner) -> int:
        """Drop the owner's waiting partial (returns how many) and refuse its later partials. Finals still run."""
        with self._cv:
            self._blocked.add(owner)
            n = self._drop_partials(owner)
            self._cv.notify_all()            # a leader of this owner waiting for riders stops waiting
            return n


class IntervalCtl:
    def __init__(self, levels=(1.0, 1.5, 2.5), up_ms=500.0, down_ms=150.0, dwell_s=2.0, hold_s=5.0, alpha=0.3):
        self.levels, self.up_ms, self.down_ms = tuple(levels), up_ms, down_ms
        self.dwell_s, self.hold_s, self.alpha = dwell_s, hold_s, alpha
        self.k, self.ewma, self.last_change, self.quiet_since = 0, None, -math.inf, None
        self._changes, self._mu = [], threading.Lock()

    def interval(self) -> float:
        return self.levels[self.k]

    def _move(self, d, now, reason) -> dict:
        self.k += d
        self.last_change = now
        ch = {"t_mono": now, "unix": round(time.time(), 3), "level_s": self.levels[self.k],
              "ewma_ms": round(self.ewma, 1), "reason": reason}
        self._changes.append(ch)
        return ch

    def observe(self, wait_ms: float, now: float = None):
        """One granted partial waited `wait_ms` for the gate. Returns the level change it caused, else None.
        Up: smoothed wait > up_ms (at most one step per dwell_s). Down (the recovery condition): smoothed wait
        < down_ms without a break for hold_s; each further step down needs another hold_s."""
        now = time.monotonic() if now is None else now
        with self._mu:
            self.ewma = wait_ms if self.ewma is None else self.alpha * wait_ms + (1 - self.alpha) * self.ewma
            if self.ewma > self.up_ms:
                self.quiet_since = None
                if self.k < len(self.levels) - 1 and now - self.last_change >= self.dwell_s:
                    return self._move(1, now, "up")
            elif self.ewma < self.down_ms:
                if self.quiet_since is None:
                    self.quiet_since = now
                if self.k > 0 and now - self.quiet_since >= self.hold_s:
                    self.quiet_since = now
                    return self._move(-1, now, "down")
            else:
                self.quiet_since = None
            return None

    def changes(self, reset: bool = False) -> list:
        with self._mu:
            out = list(self._changes)
            if reset:
                self._changes = []
        return out
