"""scripts/meeting_run.py against fakes only (tests/fakes.py; the real gateway code with a fake ASR worker and a fake
diarization worker on free ports): offline chunks posted to /transcribe, live streaming as an MVP session with speaker
labels, and the whole command writing hypotheses + a manifest. Needs envs/gateway (fastapi, websockets, httpx)."""
import json
import os

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("websockets")
pytest.importorskip("httpx")

from scripts import meeting_run as mr  # noqa: E402
from tests.fakes import SR, continuous_talk, free_port, speech_like, start_fake_diar  # noqa: E402


@pytest.fixture
def fake_diar(monkeypatch):
    from common import registry
    port = free_port()
    srv = start_fake_diar(port, lambda ms: 0)
    monkeypatch.setitem(registry.DIAR, "port", port)          # never the real diarization worker
    yield srv
    srv.stop()


def test_offline_posts_short_chunks_to_the_worker(fake_asr):
    audio = continuous_talk(n=17)                              # ~69 s of talk with short gaps: crosses 60 s
    rows = mr.run_offline(audio, f"http://127.0.0.1:{fake_asr.port}/transcribe", max_s=28.0)
    assert len(rows) >= 3 and fake_asr.transcribe_calls == len(rows)
    for r in rows:
        assert r["end_ms"] - r["start_ms"] <= 28000 and r["speaker"] is None
        assert r["text"] == f"part {r['end_ms'] - r['start_ms']}ms"           # the fake echoes the chunk length
        assert not (r["start_ms"] < 57000 and r["end_ms"] > 63000)


async def test_live_streams_one_session_with_labels(gateway_url, gateway_module, fake_diar):
    rows, info = await mr.stream_live(speech_like(reps=3), gateway_url, "fake_asr", gateway_module.SESSIONS_DIR,
                                      diar=True, speed=4.0, tail_s=10.0)
    assert len(rows) == 3 and info["reconnects"] == 0 and info["session"]
    assert all(r["speaker"] == "S1" and r["text"].startswith("u") for r in rows)
    assert [u["utt_id"] for u in gateway_module.STORE.utterances(info["session"])]


def test_command_writes_hypotheses_and_manifest(tmp_path, gateway_url, gateway_module, fake_diar):
    import soundfile as sf
    audio = tmp_path / "m1" / "audio.wav"
    audio.parent.mkdir()
    sf.write(str(audio), np.concatenate([speech_like(reps=2), np.zeros(SR, "<i2")]), SR, subtype="PCM_16")
    (audio.parent / "terms.tsv").write_text("예산안\tterm\n", encoding="utf-8")
    out = tmp_path / "run1"
    mr.main([str(audio), str(out), "--models", "fake_asr", "nope", "--gateway", gateway_url,
             "--sessions-dir", gateway_module.SESSIONS_DIR, "--speed", "4", "--diar-models", "fake_asr",
             "--tail", "10"])
    with open(out / "manifest.json", encoding="utf-8") as f:
        man = json.load(f)
    assert [(e["model"], e["mode"]) for e in man] == [("fake_asr", "offline"), ("fake_asr", "live")]
    assert all(e["name"] == "m1" and e["ref"] == str(audio.parent / "ref.tsv") and e["terms"] for e in man)
    with open(man[1]["hyp_rows"], encoding="utf-8") as f:
        live = json.load(f)
    assert len(live) == 2 and live[0]["speaker"] == "S1" and man[1]["session"]
    with open(out / "run.json", encoding="utf-8") as f:
        run = json.load(f)
    assert {(r["model"], r["mode"]) for r in run["runs"] if r.get("error")} == {("nope", "offline"), ("nope", "live")}
    assert os.path.exists(out / "hyp_fake_asr_offline.json")
