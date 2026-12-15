"""The final-first gate wired into a re-decoding session and the Cohere engine (STT_SCHED): a partial dropped because
its utterance ended makes step() return None at once; a fresh partial decodes the audio that arrived while it waited;
the adaptive interval sets how much new audio a step needs; finals record how long they waited from the `end`.
torch and transformers are replaced by stubs when missing so this runs in the gateway's environment."""
import importlib
import sys
import threading
import time
import types

import numpy as np
import pytest

from engines.sched import Gate

SR = 16000


@pytest.fixture
def mods(monkeypatch):
    """engines.base and engines.cohere imported against stub torch / transformers (real ones when installed)."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        torch = types.ModuleType("torch")
        torch.bfloat16 = torch.float32 = "dtype"
        torch.inference_mode = lambda: (lambda f: f)
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        tf = types.ModuleType("transformers")
        tf.AutoModelForSpeechSeq2Seq = tf.AutoProcessor = object
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "transformers", tf)
    saved = {k: sys.modules.pop(k) for k in ("engines.base", "engines.cohere") if k in sys.modules}
    base = importlib.import_module("engines.base")
    cohere = importlib.import_module("engines.cohere")
    yield types.SimpleNamespace(base=base, cohere=cohere)
    for k in ("engines.base", "engines.cohere"):
        sys.modules.pop(k, None)
    sys.modules.update(saved)


class Inputs(dict):
    def to(self, *a, **k):
        return self


class Proc:
    def __init__(self):
        self.lens = []

    def apply_transcription_request(self, audio, **k):
        self.lens.append(len(audio))
        return Inputs(n=len(audio), attention_mask=None)

    def decode(self, seqs, **k):
        return [f"t{seqs}"]

    def align_word_timestamps(self, rows, *a, **k):
        return [{"chunks": [{"text": rows[0], "timestamp": (0.0, 0.5)}]}]


class Model:
    device, dtype = "cpu", "dtype"

    def __init__(self, run_s=0.0):
        self.run_s, self.started = run_s, threading.Event()

    def generate(self, n=0, return_alignment_logits=False, **k):
        self.started.set()
        time.sleep(self.run_s)
        return types.SimpleNamespace(sequences=n, alignment_logits=None) if return_alignment_logits else n


def engine(mods, sched, run_s=0.0):
    e = mods.cohere.CohereEngine(sched=sched)
    e.proc, e.model = Proc(), Model(run_s)
    return e


def busy(e, seconds):
    """Hold the engine's GPU slot from another thread (someone else's final running)."""
    ev = threading.Event()

    def run():
        with e.gate.slot("final", object()) if e.gate else e.lock:
            ev.set()
            time.sleep(seconds)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    ev.wait(2)
    return t


def test_sched_mode_comes_from_the_environment_and_base_keeps_the_plain_lock(mods, monkeypatch):
    monkeypatch.setenv("STT_SCHED", "prio")
    e = mods.cohere.CohereEngine()
    assert e.sched == "prio" and e.gate is not None and not e.fresh and e.interval_ctl is None
    monkeypatch.setenv("STT_SCHED", "base")                     # the way back to the pre-phase-3 behaviour
    b = mods.cohere.CohereEngine()
    assert b.sched == "base" and b.gate is None


def test_fresh_is_the_default_and_batching_stays_off(mods, monkeypatch):
    monkeypatch.delenv("STT_SCHED", raising=False)
    monkeypatch.delenv("STT_PBATCH", raising=False)
    e = mods.cohere.CohereEngine()
    assert e.sched == "fresh" and e.gate is not None and e.fresh and e.interval_ctl is None
    assert e.batch is None and e.batch_param() is None
    monkeypatch.setenv("STT_SCHED", "")                         # set but empty: still the default
    assert mods.cohere.CohereEngine().sched == "fresh"
    with pytest.raises(ValueError):
        mods.cohere.CohereEngine(sched="fastest")


def test_end_drops_the_waiting_partial_and_step_returns_none_at_once(mods):
    e = engine(mods, "fresh")
    s = e.new_session()
    s.feed(np.zeros(SR * 2, np.float32))
    holder = busy(e, 0.6)
    out = []
    w = threading.Thread(target=lambda: out.append(s.step()), daemon=True)
    w.start()
    while e.gate.waiting() < 1:
        time.sleep(0.005)
    t0 = time.time()
    assert s.end_requested() == 1
    w.join(1)
    assert out == [None] and time.time() - t0 < 0.3 and s.done_n == 0
    assert s.step() is None                                  # later partials of the ended utterance are refused
    holder.join(2)
    assert s.finish() == f"t{SR * 2}"                        # the final still runs
    recs = e.calls.take()
    assert [r["kind"] for r in recs] == ["partial", "partial", "final"]
    assert recs[0]["cancelled"] and recs[1]["cancelled"] and not recs[2].get("cancelled")


def test_prio_mode_does_not_drop_partials_at_the_end(mods):
    e = engine(mods, "prio")
    s = e.new_session()
    s.feed(np.zeros(SR * 2, np.float32))
    assert s.end_requested() == 0
    assert s.step()[0] == f"t{SR * 2}"


def test_a_fresh_partial_decodes_the_audio_that_arrived_while_it_waited(mods):
    e = engine(mods, "fresh")
    s = e.new_session()
    s.feed(np.zeros(SR, np.float32))
    holder = busy(e, 0.3)
    out = []
    w = threading.Thread(target=lambda: out.append(s.step()), daemon=True)
    w.start()
    while e.gate.waiting() < 1:
        time.sleep(0.005)
    s.feed(np.zeros(SR // 2, np.float32))                    # 0.5 s more arrives while the partial waits
    holder.join(2)
    w.join(2)
    text, audio_ms, _ = out[0]
    assert text == f"t{SR * 3 // 2}" and audio_ms == 1500 and s.done_n == SR * 3 // 2
    (rec,) = [r for r in e.calls.take() if r["kind"] == "partial"]
    assert rec["audio_s"] == 1.5 and rec["fresh_s"] == 0.5 and rec["pre_in_ms"] >= 0


def test_prio_mode_decodes_the_audio_taken_when_the_partial_was_asked_for(mods):
    e = engine(mods, "prio")
    s = e.new_session()
    s.feed(np.zeros(SR, np.float32))
    holder = busy(e, 0.3)
    out = []
    w = threading.Thread(target=lambda: out.append(s.step()), daemon=True)
    w.start()
    while e.gate.waiting() < 1:
        time.sleep(0.005)
    s.feed(np.zeros(SR // 2, np.float32))
    holder.join(2)
    w.join(2)
    assert out[0][0] == f"t{SR}" and out[0][1] == 1000


def test_the_adaptive_interval_sets_how_much_new_audio_a_step_needs(mods):
    e = engine(mods, "adapt")
    e.interval_ctl.k = 2                                     # 2.5 s under overload
    s = e.new_session()
    s.feed(np.zeros(SR * 2, np.float32))
    assert s.step() is None
    s.feed(np.zeros(SR // 2, np.float32))
    assert s.step()[1] == 2500


def test_records_split_the_call_into_phases_and_time_a_final_from_its_end(mods):
    e = engine(mods, "base", run_s=0.05)
    s = e.new_session()
    s.feed(np.zeros(SR, np.float32))
    holder = busy(e, 0.2)
    s.end_requested()
    s.finish()
    holder.join(1)
    (rec,) = e.calls.take()
    assert rec["kind"] == "final" and rec["sched"] == "base"
    for k in ("pre_ms", "xfer_ms", "gen_ms", "post_ms", "wait_ms", "run_ms", "req_ms"):
        assert rec[k] >= 0, k
    assert rec["req_ms"] >= rec["wait_ms"] >= 100 and rec["gen_ms"] >= 45


def test_interval_changes_are_logged_with_the_calls(mods):
    e = engine(mods, "adapt")
    e.interval_ctl.up_ms = -1                                # every wait counts as overload
    s = e.new_session()
    s.feed(np.zeros(SR * 2, np.float32))
    s.step()
    kinds = [r["kind"] for r in e.calls.take()]
    assert kinds == ["partial", "interval"]


def test_disconnect_while_a_partial_waits_frees_the_caller(mods):
    """The worker calls end_requested() when the connection closes: no thread is left waiting on the GPU."""
    e = engine(mods, "fresh")
    s = e.new_session()
    s.feed(np.zeros(SR * 2, np.float32))
    holder = busy(e, 1.0)
    w = threading.Thread(target=s.step, daemon=True)
    w.start()
    while e.gate.waiting() < 1:
        time.sleep(0.005)
    s.end_requested()
    s.close()
    w.join(0.5)
    assert not w.is_alive()
    holder.join(2)


def test_gate_is_shared_by_all_sessions_of_an_engine(mods):
    e = engine(mods, "prio")
    assert isinstance(e.gate, Gate)
    a, b = e.new_session(), e.new_session()
    assert a.e.gate is b.e.gate
