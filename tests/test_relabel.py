"""Speaker re-labeling of a finished meeting from a few lines the user labeled (server/mvp/relabel.py, api.py, store.py)."""
import asyncio
import json
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from server.mvp import api, relabel

SID = "0123abcd-0000-4000-8000-0000000000dd"
T0 = 1_800_000_000_000


def test_assign_nearest_examples_and_unsure():
    e = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [.9, .1, 0], [.1, .9, 0], [.7, .7, 0], [1, 0, 0]], float)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    got = relabel.assign(e, [2000] * 7 + [400], {"S3": [0, 1], "S1": [2, 3]})
    assert got[:6] == [("S3", False), ("S3", False), ("S1", False), ("S1", False), ("S3", False), ("S1", False)]
    assert got[6][1] is True                 # as close to one as to the other
    assert got[7] == ("S3", True)            # too short to be sure


def test_examples_keep_the_users_speaker():
    e = np.array([[1, 0], [0, 1], [0, 1], [0, 1]], float)      # row 0 sounds unlike its own group
    assert relabel.assign(e, [2000] * 4, {"S1": [0, 1], "S2": [2, 3]})[0] == ("S1", False)


@pytest.fixture
def client(gateway_module, monkeypatch):
    st = gateway_module.STORE
    st.open(SID, {"model": "cohere"})
    for i in range(8):
        st.append_final(SID, {"utt_id": f"mic-{i}", "source": "mic", "start_ms": i * 2000, "end_ms": i * 2000 + 1500,
                              "start_unix_ms": T0 + i * 2000, "text": f"발화 {i}", "speaker": "S1" if i % 2 else "S2"})
    st.append_final(SID, {"utt_id": "sys-0", "source": "sys", "start_ms": 0, "end_ms": 1500, "start_unix_ms": T0 + 99000,
                          "text": "원격 발화"})
    st.write_audio(SID, "mic", 0, np.arange(16 * 16000) % 100)
    calls = []

    async def fake(spans, examples, audio):
        calls.append((spans, examples, audio))
        ex = {i: k for k, v in examples.items() for i in v}
        return [[ex.get(i, "S3"), i == 7] for i in range(len(spans))], 12
    monkeypatch.setattr(api, "run_relabel", fake)
    with TestClient(gateway_module.app) as c:
        c.calls = calls
        yield c


def fix(c, utt, spk):
    return c.put(f"/api/sessions/{SID}/utterances/{utt}/speaker", json={"speaker": spk})


def spk(c):
    return {u["utt_id"]: (u.get("speaker"), u.get("speaker_by"), u.get("speaker_unsure"))
            for u in c.get(f"/api/sessions/{SID}").json()["utterances"]}


def test_fix_one_line_and_take_it_back(client):
    assert fix(client, "mic-0", "S3").status_code == 200
    assert spk(client)["mic-0"] == ("S3", "user", None)
    assert fix(client, "mic-0", None).status_code == 200
    assert spk(client)["mic-0"] == ("S2", None, None)
    assert fix(client, "mic-99", "S3").status_code == 404
    assert fix(client, "sys-0", "S3").status_code == 404        # the remote side has no speaker numbers
    assert fix(client, "mic-0", "홍길동").status_code == 400


def test_relabel_then_undo(client):
    for u, s in (("mic-0", "S1"), ("mic-1", "S1"), ("mic-2", "S2")):
        fix(client, u, s)
    r = client.post(f"/api/sessions/{SID}/relabel")
    assert r.status_code == 400 and "화자 2" in r.json()["error"] and not client.calls
    fix(client, "mic-3", "S2")
    r = client.post(f"/api/sessions/{SID}/relabel")
    assert r.status_code == 200, r.text
    (spans, examples, audio), = client.calls
    assert len(spans) == 8 and examples == {"S1": [0, 1], "S2": [2, 3]}         # sys-0 left out
    assert len(audio) == 8 * 1500 * 32 and np.frombuffer(audio, "<i2")[1500 * 16] == 2000 * 16 % 100
    got = spk(client)
    assert got["mic-0"] == ("S1", "user", None) and got["mic-5"] == ("S3", "auto", False) and got["mic-7"] == ("S3", "auto", True)
    assert r.json()["changed"] == 4 and r.json()["unsure"] == 1
    assert "화자 3: 발화 5" in client.get(f"/api/sessions/{SID}/export?fmt=txt").text
    fix(client, "mic-5", "S2")                                       # by hand beats automatic, also afterwards
    assert spk(client)["mic-5"] == ("S2", "user", None)
    assert client.delete(f"/api/sessions/{SID}/relabel").status_code == 200
    got = spk(client)
    assert got["mic-7"] == ("S1", None, None) and got["mic-0"][0] == "S1" and got["mic-5"][0] == "S2"


def test_no_voice_data_is_stored(client, gateway_module):
    for u, s in (("mic-0", "S1"), ("mic-1", "S1"), ("mic-2", "S2"), ("mic-3", "S2")):
        fix(client, u, s)
    client.post(f"/api/sessions/{SID}/relabel")
    ev = gateway_module.STORE.events(SID, "relabel")[-1]
    assert set(ev) == {"type", "labels"} and all(set(v) == {"speaker", "unsure"} for v in ev["labels"].values())


def test_relabel_without_audio(client, gateway_module):
    import os
    for u, s in (("mic-0", "S1"), ("mic-1", "S1"), ("mic-2", "S2"), ("mic-3", "S2")):
        fix(client, u, s)
    os.remove(os.path.join(gateway_module.STORE._dir(SID), "mic.raw"))
    r = client.post(f"/api/sessions/{SID}/relabel")
    assert r.status_code == 409 and "녹음" in r.json()["error"] and not client.calls


def test_failure_changes_nothing(client, monkeypatch):
    for u, s in (("mic-0", "S1"), ("mic-1", "S1"), ("mic-2", "S2"), ("mic-3", "S2")):
        fix(client, u, s)
    before = spk(client)

    async def bad(*a):
        raise RuntimeError("boom")
    monkeypatch.setattr(api, "run_relabel", bad)
    assert client.post(f"/api/sessions/{SID}/relabel").status_code == 502
    assert spk(client) == before


def test_run_relabel_process(tmp_path, monkeypatch):
    """The real pipe protocol, with a stand-in program."""
    p = tmp_path / "fake.py"
    p.write_text("import sys,json\nr=json.loads(sys.stdin.buffer.readline());n=len(sys.stdin.buffer.read())\n"
                 "print(json.dumps({'labels':[['S1',False]]*len(r['spans']),'ms':n}))")
    monkeypatch.setattr(api, "RELABEL_CMD", [sys.executable, str(p)])
    assert asyncio.run(api.run_relabel([[0, 10], [10, 20]], {"S1": [0]}, b"\0" * 640)) == ([["S1", False]] * 2, 640)
    p.write_text("import sys;sys.exit('no model')")
    with pytest.raises(RuntimeError, match="no model"):
        asyncio.run(api.run_relabel([[0, 10]], {"S1": [0]}, b"\0" * 320))
