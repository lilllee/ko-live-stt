import pytest
from fastapi.testclient import TestClient

SID = "0123abcd-0000-4000-8000-0000000000cc"


@pytest.fixture
def client(gateway_module):
    st = gateway_module.STORE
    st.open(SID, {"model": "qwen_ko"})
    st.append_final(SID, {"utt_id": "mic-0", "source": "mic", "start_ms": 0, "end_ms": 1000,
                          "start_unix_ms": 1_800_000_000_000, "text": "견적서 보내 주세요", "speaker": "S1"})
    st.append_final(SID, {"utt_id": "mic-2000", "source": "mic", "start_ms": 2000, "end_ms": 3000,
                          "start_unix_ms": 1_800_000_002_000, "text": "네 알겠습니다", "speaker": "S2"})
    with TestClient(gateway_module.app) as c:
        yield c


def test_list_get_export(client):
    (item,) = client.get("/api/sessions").json()
    assert item["id"] == SID and item["n_utts"] == 2
    j = client.get(f"/api/sessions/{SID}").json()
    assert [u["text"] for u in j["utterances"]] == ["견적서 보내 주세요", "네 알겠습니다"] and j["summary"] is None
    r = client.get(f"/api/sessions/{SID}/export?fmt=txt")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    assert "화자 1: 견적서 보내 주세요" in r.text


def test_put_speakers_and_md_export(client, gateway_module):
    r = client.put(f"/api/sessions/{SID}/speakers", json={"S1": "김대리"})
    assert r.json()["speakers"] == {"S1": "김대리"}
    gateway_module.STORE.save_summary(SID, "## 요약\n- 견적서 발송", {"model": "m", "ms": 1})
    md = client.get(f"/api/sessions/{SID}/export?fmt=md").text
    assert md.index("## 요약") < md.index("김대리: 견적서 보내 주세요")
    assert client.put(f"/api/sessions/{SID}/speakers", json={"S1": ""}).json()["speakers"] == {}
    assert client.put(f"/api/sessions/{SID}/speakers", json={"X9": "a"}).status_code == 400


def test_speaker_name_keys(client):
    # the diarization worker labels up to 8 speakers per connection; after it reconnects the new connection's
    # speakers are numbered from S9 (S17, ...), since nobody knows whether they are the same people
    assert client.put(f"/api/sessions/{SID}/speakers", json={"S8": "박과장"}).json()["speakers"]["S8"] == "박과장"
    assert client.put(f"/api/sessions/{SID}/speakers", json={"S9": "a"}).json()["speakers"]["S9"] == "a"
    for bad in ("S0", "S1000", "S01", "s1"):
        assert client.put(f"/api/sessions/{SID}/speakers", json={bad: "a"}).status_code == 400


def test_json_export(client):
    j = client.get(f"/api/sessions/{SID}/export?fmt=json").json()
    assert j["meta"]["id"] == SID and len(j["utterances"]) == 2


def test_unknown_session_404(client):
    assert client.get("/api/sessions/ffffffff-0000-4000-8000-000000000000").status_code == 404
    assert client.get("/api/sessions/..%2Fx").status_code in (404, 400)


def test_audio_wav_404(client):
    assert client.get(f"/api/sessions/{SID}/audio/mic.wav").status_code == 404


def test_audio_wav(client, gateway_module):
    import numpy as np
    gateway_module.STORE.write_audio(SID, "mic", 0, np.zeros(1600, "<i2"))
    r = client.get(f"/api/sessions/{SID}/audio/mic.wav")
    assert r.status_code == 200 and r.content[:4] == b"RIFF"


def test_status_busy(client, gateway_module):
    assert client.get("/api/mvp/status").json()["busy"] is False
    gateway_module.UPSTREAM_OPEN["qwen_ko"] = 7
    j = client.get("/api/mvp/status").json()
    assert j["busy"] is True and j["conns"]["qwen_ko"] == 7 and j["llm"] is False


def test_summary_503_without_llm(client):
    assert client.post(f"/api/sessions/{SID}/summary").status_code == 503


def test_summary_with_llm(client, gateway_module, monkeypatch):
    seen = {}

    async def fake_chat(system, user, **kw):
        seen["user"] = user
        return "## 요약\n- 견적서", "fake-llm"
    monkeypatch.setattr(gateway_module, "LLM_URL", "http://llm")
    monkeypatch.setattr(gateway_module, "llm_chat", fake_chat)
    r = client.post(f"/api/sessions/{SID}/summary").json()
    assert r["text"].startswith("## 요약") and r["model"] == "fake-llm"
    assert "견적서 보내 주세요" in seen["user"]
    assert client.get(f"/api/sessions/{SID}").json()["summary"].startswith("## 요약")
