"""Dynamic partial batching (phase 3 task 3, STT_PBATCH): a partial that gets the GPU takes other waiting partials
along in one generate call; finals are never batched and a final arriving stops the extra wait."""
import threading
import time

import numpy as np
import pytest

from engines.sched import BatchCfg, Cancelled, Gate, parse_batch
from tests.test_sched_session import SR, Inputs, Model, Proc, busy, mods  # noqa: F401  (fixture)


def test_batch_config_from_the_environment_string():
    assert parse_batch(None) is None and parse_batch("") is None and parse_batch("max=1") is None
    assert parse_batch("max=4,wait=10,buckets=2/4/8/12/15") == BatchCfg(4, 0.010, (2.0, 4.0, 8.0, 12.0, 15.0))
    assert parse_batch("max=8") == BatchCfg(8, 0.0, None)
    for bad in ("max=0", "max=x", "wait=-1,max=2", "max=2,buckets=4/2", "max=2,size=3"):
        with pytest.raises(ValueError):
            parse_batch(bad)


def queue_partials(g, specs):
    """Threads asking for partial slots, (owner, seconds of audio) in arrival order; returns their tickets."""
    out, ths = {}, []
    for owner, sec in specs:
        def run(owner=owner, sec=sec):
            try:
                out[owner] = g.acquire("partial", owner, n=int(sec * SR))
            except Cancelled:
                out[owner] = "cancelled"
        th = threading.Thread(target=run, daemon=True)
        th.start()
        ths.append(th)
        while g.waiting() < len(ths):
            time.sleep(0.002)
    return out, ths


def hold(g, seconds):
    ev = threading.Event()

    def run():
        with g.slot("final", object()):
            ev.set()
            time.sleep(seconds)
    th = threading.Thread(target=run, daemon=True)
    th.start()
    ev.wait(2)
    return th


def test_the_partial_that_gets_the_gate_takes_waiting_partials_of_others_up_to_max():
    g = Gate(batch=BatchCfg(3, 0.0, None))
    h = hold(g, 0.2)
    out, ths = queue_partials(g, [("a", 1), ("b", 1), ("c", 1), ("d", 1)])
    h.join(2)
    ths[0].join(2)
    lead = out["a"]
    assert not lead.taken
    riders = g.gather(lead)
    assert [r.owner for r in riders] == ["b", "c"]
    ths[1].join(2), ths[2].join(2)
    assert out["b"] is riders[0] and out["b"].taken and out["c"].taken
    assert g.waiting() == 1                                       # d waits for the next turn
    g.release()
    ths[3].join(2)
    assert not out["d"].taken                                      # it got the gate itself
    g.release()


def test_only_partials_of_the_same_length_bucket_ride_along():
    g = Gate(batch=BatchCfg(4, 0.0, (2.0, 4.0, 8.0, 12.0, 15.0)))
    h = hold(g, 0.2)
    out, ths = queue_partials(g, [("a", 1.0), ("b", 3.0), ("c", 1.5), ("d", 9.0)])
    h.join(2)
    ths[0].join(2)
    assert [r.owner for r in g.gather(out["a"])] == ["c"]
    g.release()


def test_a_final_arriving_stops_the_extra_wait_and_runs_first():
    g = Gate(batch=BatchCfg(4, 1.0, None))
    order = []
    lead = g.acquire("partial", "a", n=SR)

    def final():
        with g.slot("final", "x"):
            order.append("final")
    th = threading.Timer(0.05, final)
    th.start()
    t0 = time.monotonic()
    riders = g.gather(lead)                                        # waits for riders, gives way to the final
    order.append("partial")
    th.join(2)
    assert riders == [] and order == ["final", "partial"] and time.monotonic() - t0 < 0.5
    g.release()


def test_extra_wait_collects_partials_that_arrive_meanwhile():
    g = Gate(batch=BatchCfg(2, 0.3, None))
    lead = g.acquire("partial", "a", n=SR)
    got = {}
    th = threading.Timer(0.05, lambda: got.setdefault("b", g.acquire("partial", "b", n=SR)))
    th.start()
    riders = g.gather(lead)
    th.join(2)
    assert [r.owner for r in riders] == ["b"] and got["b"] is riders[0]
    g.release()


def test_an_owner_whose_utterance_ended_while_its_leader_gave_way_is_dropped():
    g = Gate(batch=BatchCfg(4, 1.0, None))
    a = type("Session", (), {})()                                  # owners are sessions (weakly referenced)
    lead = g.acquire("partial", a, n=SR)

    def final_and_end():
        with g.slot("final", "x"):
            g.cancel(a)
    threading.Timer(0.05, final_and_end).start()
    assert g.gather(lead) is None                                  # dropped: the gate is not held any more
    with g.slot("final", "y"):                                     # and nobody else holds it either
        pass


# ---- the engine


class BProc(Proc):
    def apply_transcription_request(self, audio, **k):
        if isinstance(audio, list):
            self.lens.append([len(a) for a in audio])
            return Inputs(n=[len(a) for a in audio], attention_mask=None)
        return super().apply_transcription_request(audio, **k)

    def decode(self, seqs, **k):
        return [f"t{s}" for s in seqs] if isinstance(seqs, list) else super().decode(seqs, **k)


def bengine(mods, monkeypatch, spec, sched="fresh", run_s=0.0):
    monkeypatch.setenv("STT_PBATCH", spec)
    e = mods.cohere.CohereEngine(sched=sched)
    e.proc, e.model = BProc(), Model(run_s)
    return e


def test_batched_partials_each_get_their_own_text_and_a_record(mods, monkeypatch):
    e = bengine(mods, monkeypatch, "max=4")
    ss = [e.new_session() for _ in range(3)]
    for s, sec in zip(ss, (1.0, 1.25, 1.5)):
        s.feed(np.zeros(int(sec * SR), np.float32))
    holder = busy(e, 0.3)
    out = {}
    ths = []
    for i, s in enumerate(ss):
        th = threading.Thread(target=lambda i=i, s=s: out.__setitem__(i, s.step()), daemon=True)
        th.start()
        ths.append(th)
        while e.gate.waiting() < i + 1:
            time.sleep(0.002)
    holder.join(2)
    for th in ths:
        th.join(2)
    assert [out[i][0] for i in range(3)] == [f"t{SR}", f"t{SR * 5 // 4}", f"t{SR * 3 // 2}"]
    assert [out[i][1] for i in range(3)] == [1000, 1250, 1500]
    recs = [r for r in e.calls.take() if r["kind"] == "partial"]
    (lead,) = [r for r in recs if not r.get("rider")]
    assert lead["batch"] == 3 and lead["pad"] == pytest.approx(1 - (1 + 1.25 + 1.5) / (3 * 1.5), abs=1e-3)
    assert sorted(r["batch"] for r in recs if r.get("rider")) == [3, 3]
    assert e.proc.lens[-1] == [SR, SR * 5 // 4, SR * 3 // 2]       # one call for all three


def test_a_lone_partial_takes_the_unbatched_path(mods, monkeypatch):
    e = bengine(mods, monkeypatch, "max=4")
    s = e.new_session()
    s.feed(np.zeros(SR, np.float32))
    assert s.step()[0] == f"t{SR}"
    (rec,) = e.calls.take()
    assert "batch" not in rec and not rec.get("rider")


def test_batching_is_off_unless_asked_and_needs_a_gate(mods, monkeypatch):
    monkeypatch.delenv("STT_PBATCH", raising=False)
    assert mods.cohere.CohereEngine(sched="fresh").batch is None
    monkeypatch.setenv("STT_PBATCH", "max=4")
    with pytest.raises(ValueError):
        mods.cohere.CohereEngine(sched="base")
    assert mods.cohere.CohereEngine(sched="fresh").batch == BatchCfg(4, 0.0, None)


def test_time_given_away_to_a_final_is_kept_on_the_leader():
    g = Gate(batch=BatchCfg(4, 1.0, None))
    lead = g.acquire("partial", "a", n=SR)

    def final():
        with g.slot("final", "x"):
            time.sleep(0.1)
    threading.Timer(0.02, final).start()
    assert g.gather(lead) == [] and 0.09 <= lead.yield_s < 0.5
    g.release()


def test_a_leader_whose_utterance_ends_stops_waiting_for_riders():
    g = Gate(batch=BatchCfg(4, 2.0, None))
    a = type("Session", (), {})()
    lead = g.acquire("partial", a, n=SR)
    threading.Timer(0.05, lambda: g.cancel(a)).start()
    t0 = time.monotonic()
    assert g.gather(lead) == [] and time.monotonic() - t0 < 0.5
    g.release()


def test_adapt_still_learns_from_batched_partials(mods, monkeypatch):
    e = bengine(mods, monkeypatch, "max=4", sched="adapt")
    seen = []
    monkeypatch.setattr(e.interval_ctl, "observe", lambda w, now=None: seen.append(w))
    ss = [e.new_session() for _ in range(3)]
    for s in ss:
        s.feed(np.zeros(SR * 3, np.float32))
    holder = busy(e, 0.3)
    ths = []
    for i, s in enumerate(ss):
        th = threading.Thread(target=s.step, daemon=True)
        th.start()
        ths.append(th)
        while e.gate.waiting() < i + 1:
            time.sleep(0.002)
    holder.join(2)
    for th in ths:
        th.join(2)
    assert len(seen) == 3 and min(seen) >= 100


def test_each_rider_gets_its_own_error(mods, monkeypatch):
    e = bengine(mods, monkeypatch, "max=4")

    def boom(**k):
        raise ValueError("gpu")
    e.model.generate = boom
    ss = [e.new_session() for _ in range(3)]
    for s in ss:
        s.feed(np.zeros(SR, np.float32))
    holder = busy(e, 0.2)
    errs = {}

    def step(i, s):
        try:
            s.step()
        except Exception as ex:          # noqa: BLE001
            errs[i] = ex
    ths = []
    for i, s in enumerate(ss):
        th = threading.Thread(target=step, args=(i, s), daemon=True)
        th.start()
        ths.append(th)
        while e.gate.waiting() < i + 1:
            time.sleep(0.002)
    holder.join(2)
    for th in ths:
        th.join(2)
    assert len(errs) == 3 and len({id(x) for x in errs.values()}) == 3
    riders = [x for x in errs.values() if not isinstance(x, ValueError)]
    assert len(riders) == 2 and all(isinstance(x.__cause__, ValueError) for x in riders)
    assert all("used_n" not in s.state for s in ss)            # a failed call leaves no decoded position behind


def test_info_reports_batching_only_when_it_is_on(mods, monkeypatch):
    monkeypatch.setenv("STT_PBATCH", "wait=10")
    e = mods.cohere.CohereEngine(sched="fresh")
    assert e.batch is None and e.batch_param() is None
    monkeypatch.setenv("STT_PBATCH", "max=4,wait=10")
    assert mods.cohere.CohereEngine(sched="fresh").batch_param() == "max=4,wait=10"
