"""Final-first GPU gate (engines/sched.py): one model call at a time; waiting finals run before waiting partials, a
running call is never interrupted, a waiting partial can be cancelled (its caller gets Cancelled instead of waiting
forever), and the partial update interval can be lengthened under overload and shortened again after it clears."""
import threading
import time

import pytest

from engines.calls import CallLog
from engines.sched import Cancelled, Gate, IntervalCtl


class Owner:
    """Stands in for one utterance's session (anything hashable and weak-referenceable)."""


def _hold(gate, kind, owner, order, run_s, started=None, errors=None):
    try:
        with gate.slot(kind, owner):
            if started is not None:
                started.set()
            order.append((kind, owner))
            time.sleep(run_s)
    except Cancelled:
        if errors is not None:
            errors.append(("cancelled", kind, owner))


def _spawn(*args, **kw):
    t = threading.Thread(target=_hold, args=args, kwargs=kw, daemon=True)
    t.start()
    return t


def _wait_queued(gate, n, timeout=2.0):
    t_end = time.time() + timeout
    while gate.waiting() < n:
        assert time.time() < t_end, "waiters did not queue"
        time.sleep(0.005)


def test_waiting_finals_run_before_waiting_partials_each_in_arrival_order():
    gate, order = Gate(), []
    a, b, c, d, first = Owner(), Owner(), Owner(), Owner(), Owner()
    started = threading.Event()
    ts = [_spawn(gate, "partial", first, order, 0.2, started=started)]
    started.wait(2)
    for i, (kind, o) in enumerate([("partial", a), ("partial", b), ("final", c), ("final", d)]):
        ts.append(_spawn(gate, kind, o, order, 0.01))
        _wait_queued(gate, i + 1)
    for t in ts:
        t.join(3)
    assert order == [("partial", first), ("final", c), ("final", d), ("partial", a), ("partial", b)]


def test_cancel_wakes_a_waiting_partial_with_cancelled_and_the_gate_stays_usable():
    gate, order, errors = Gate(), [], []
    a, holder = Owner(), Owner()
    started = threading.Event()
    h = _spawn(gate, "final", holder, order, 0.5, started=started)
    started.wait(2)
    w = _spawn(gate, "partial", a, order, 0.01, errors=errors)
    _wait_queued(gate, 1)
    t0 = time.time()
    assert gate.cancel(a) == 1
    w.join(1)
    assert not w.is_alive() and time.time() - t0 < 0.3        # woken at once, not after the holder finishes
    assert errors == [("cancelled", "partial", a)]
    h.join(2)
    with gate.slot("partial", Owner()):
        pass


def test_cancel_does_not_interrupt_a_running_call():
    gate, order, errors = Gate(), [], []
    a = Owner()
    started = threading.Event()
    t = _spawn(gate, "partial", a, order, 0.2, started=started, errors=errors)
    started.wait(2)
    assert gate.cancel(a) == 0
    t.join(2)
    assert order == [("partial", a)] and errors == []


def test_after_cancel_that_owner_gets_no_more_partials_but_its_final_runs():
    gate = Gate()
    a = Owner()
    gate.cancel(a)
    with pytest.raises(Cancelled):
        with gate.slot("partial", a):
            pass
    with gate.slot("final", a):
        pass
    with gate.slot("partial", Owner()):                         # other owners are unaffected
        pass


def test_a_newer_partial_of_the_same_owner_replaces_the_waiting_one():
    gate, order, errors = Gate(), [], []
    a, b, holder = Owner(), Owner(), Owner()
    started = threading.Event()
    h = _spawn(gate, "final", holder, order, 0.3, started=started)
    started.wait(2)
    old = _spawn(gate, "partial", a, order, 0.01, errors=errors)
    _wait_queued(gate, 1)
    other = _spawn(gate, "partial", b, order, 0.01, errors=errors)
    _wait_queued(gate, 2)
    new = _spawn(gate, "partial", a, order, 0.01, errors=errors)
    for t in (h, old, other, new):
        t.join(3)
    assert errors == [("cancelled", "partial", a)]
    assert order == [("final", holder), ("partial", b), ("partial", a)]


def test_a_failing_call_releases_the_gate():
    gate = Gate()
    with pytest.raises(RuntimeError):
        with gate.slot("final", Owner()):
            raise RuntimeError("cuda")
    done = threading.Event()
    threading.Thread(target=lambda: (gate.slot("partial", Owner()).__enter__(), done.set()), daemon=True).start()
    assert done.wait(1)


def test_calllog_records_a_cancelled_call_as_dropped_and_reraises():
    log, gate = CallLog(), Gate()
    a, holder = Owner(), Owner()
    started = threading.Event()
    h = _spawn(gate, "final", holder, [], 0.2, started=started)
    started.wait(2)
    out = []

    def call():
        try:
            with log.timed(gate.slot("partial", a), "partial", 2.0):
                pass
        except Cancelled:
            out.append("cancelled")

    w = threading.Thread(target=call, daemon=True)
    w.start()
    _wait_queued(gate, 1)
    gate.cancel(a)
    w.join(1)
    h.join(1)
    (rec,) = log.take()
    assert out == ["cancelled"]
    assert rec["kind"] == "partial" and rec["cancelled"] is True and rec["run_ms"] == 0 and rec["wait_ms"] >= 0


def test_calllog_span_fills_a_record_the_caller_appends_later():
    log, lock = CallLog(), threading.Lock()
    rec = {"kind": "final", "audio_s": 1.0, "pre_ms": 3.0}
    with log.span(lock, rec):
        time.sleep(0.03)
    assert log.take() == []                                    # the caller adds it once post-processing is timed
    rec["post_ms"] = 1.0
    log.add(rec)
    (r,) = log.take()
    assert r["run_ms"] >= 25 and r["wait_ms"] < 20 and r["pre_ms"] == 3.0 and r["post_ms"] == 1.0 and "t" in r


def test_interval_steps_up_under_sustained_waits_and_back_down_after_a_quiet_hold():
    c = IntervalCtl(levels=(1.0, 1.5, 2.5), up_ms=500, down_ms=150, dwell_s=2.0, hold_s=5.0, alpha=1.0)
    assert c.interval() == 1.0
    c.observe(900, now=0.0)
    assert c.interval() == 1.5
    c.observe(900, now=1.0)                                    # within dwell: no second step yet
    assert c.interval() == 1.5
    c.observe(900, now=2.5)
    assert c.interval() == 2.5
    c.observe(900, now=5.0)
    assert c.interval() == 2.5                                 # top level
    c.observe(100, now=6.0)                                    # quiet starts
    c.observe(100, now=9.0)
    assert c.interval() == 2.5                                 # not quiet for hold_s yet
    c.observe(100, now=11.1)
    assert c.interval() == 1.5
    c.observe(300, now=12.0)                                   # between thresholds: the quiet clock restarts
    c.observe(100, now=13.0)
    c.observe(100, now=17.0)
    assert c.interval() == 1.5
    c.observe(100, now=18.1)
    assert c.interval() == 1.0
    assert [(round(x["t_mono"], 1), x["level_s"]) for x in c.changes()] == [(0.0, 1.5), (2.5, 2.5), (11.1, 1.5), (18.1, 1.0)]


def test_interval_ewma_smooths_a_single_long_wait():
    c = IntervalCtl(levels=(1.0, 1.5, 2.5), up_ms=500, down_ms=150, dwell_s=2.0, hold_s=5.0, alpha=0.3)
    c.observe(100, now=0.0)
    c.observe(1200, now=0.5)                                   # 0.3*1200 + 0.7*100 = 430 < 500
    assert c.interval() == 1.0
