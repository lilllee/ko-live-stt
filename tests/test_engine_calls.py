"""Every model call is recorded (kind, audio length, time waiting for the GPU lock, time running) so a load test can
tell partial re-decodes, finals and re-transcriptions apart and see the queue in front of the GPU."""
import threading
import time

import numpy as np
import pytest

from engines.calls import CallLog


def _call(log, lock, kind, run_s):
    with log.timed(lock, kind, 1.5):
        time.sleep(run_s)


def test_a_call_records_kind_audio_wait_and_run():
    log, lock = CallLog(), threading.Lock()
    _call(log, lock, "partial", 0.05)
    (c,) = log.take()
    assert c["kind"] == "partial" and c["audio_s"] == 1.5
    assert c["wait_ms"] < 20 and c["run_ms"] >= 45


def test_wait_is_the_queue_in_front_of_the_lock():
    log, lock = CallLog(), threading.Lock()
    ts = [threading.Thread(target=_call, args=(log, lock, k, 0.2)) for k in ("partial", "final")]
    for t in ts:
        t.start()
        time.sleep(0.02)                 # the final arrives while the partial holds the lock
    for t in ts:
        t.join()
    by = {c["kind"]: c for c in log.take()}
    assert by["partial"]["wait_ms"] < 20
    assert by["final"]["wait_ms"] >= 150
    assert by["final"]["run_ms"] >= 190


def test_take_with_reset_empties_the_log():
    log, lock = CallLog(), threading.Lock()
    _call(log, lock, "offline", 0)
    assert len(log.take(reset=True)) == 1
    assert log.take() == []


def test_a_failing_call_is_still_recorded_and_releases_the_lock():
    log, lock = CallLog(), threading.Lock()
    with pytest.raises(RuntimeError):
        with log.timed(lock, "final", 1.0):
            raise RuntimeError("cuda")
    assert not lock.locked()
    assert [c["kind"] for c in log.take()] == ["final"]


def test_cohere_labels_partials_finals_and_offline_calls():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from engines.base import SR
    from engines.cohere import CohereEngine

    class Inputs(dict):
        def to(self, *a, **k):
            return self

    class Out:
        sequences, alignment_logits = torch.zeros(1, 2), None

    class Proc:
        def apply_transcription_request(self, audio, **k):
            return Inputs(input_features=torch.zeros(1), attention_mask=torch.ones(1, 1))

        def decode(self, seqs, **k):
            return ["안녕 하세요"]

        def align_word_timestamps(self, *a, **k):
            return [{"chunks": [{"text": "안녕", "timestamp": (0.0, 0.4)}, {"text": "하세요", "timestamp": (0.4, 0.9)}]}]

    class Model:
        device, dtype = "cpu", torch.float32

        def generate(self, return_alignment_logits=False, **k):
            return Out() if return_alignment_logits else torch.zeros(1, 2)

    e = CohereEngine()
    e.proc, e.model = Proc(), Model()
    audio = np.zeros(SR * 2, np.float32)
    e.decode(audio, {}, final=False)
    e.decode(audio, {}, final=True)
    e.transcribe(audio)
    assert [(c["kind"], c["audio_s"]) for c in e.calls.take()] == [("partial", 2.0), ("final", 2.0), ("offline", 2.0)]
