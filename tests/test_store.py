import json
import os

import numpy as np
import pytest

from server.mvp.store import SessionStore

SID = "0123abcd-0000-4000-8000-000000000001"


def rec(utt_id, start, end, source="mic", text="x"):
    return {"utt_id": utt_id, "source": source, "start_ms": start, "end_ms": end, "text": text}


def test_open_creates_dir_and_meta(tmp_path):
    st = SessionStore(str(tmp_path))
    d = st.open(SID, {"model": "qwen_ko"})
    assert d.endswith("_0123abcd")
    m = st.meta(SID)
    assert m["id"] == SID and m["model"] == "qwen_ko" and m["created_unix_ms"] > 0
    st.open(SID, {"fuse": "cohere"})
    m2 = st.meta(SID)
    assert m2["created_unix_ms"] == m["created_unix_ms"] and m2["fuse"] == "cohere" and m2["model"] == "qwen_ko"


@pytest.mark.parametrize("bad", ["../etc", "a/b", "", "zzzzzzzz-not-hex"])
def test_rejects_bad_session_id(tmp_path, bad):
    with pytest.raises(ValueError):
        SessionStore(str(tmp_path)).open(bad, {})


def test_append_and_dedup(tmp_path):
    st = SessionStore(str(tmp_path)); st.open(SID, {})
    assert st.append_final(SID, rec("mic-0", 0, 2000)) is True
    assert st.append_final(SID, rec("mic-800", 800, 2600)) is False
    assert st.append_final(SID, rec("mic-1900", 1900, 4000)) is True
    assert [u["utt_id"] for u in st.utterances(SID)] == ["mic-0", "mic-1900"]


def test_dedup_is_per_source(tmp_path):
    st = SessionStore(str(tmp_path)); st.open(SID, {})
    assert st.append_final(SID, rec("mic-0", 0, 2000, "mic"))
    assert st.append_final(SID, rec("sys-0", 0, 2000, "sys"))


def test_dedup_survives_new_store_instance(tmp_path):
    st = SessionStore(str(tmp_path)); st.open(SID, {})
    assert st.append_final(SID, rec("mic-0", 0, 2000))
    st2 = SessionStore(str(tmp_path))
    assert st2.append_final(SID, rec("mic-100", 100, 2000)) is False
    assert st2.meta(SID)["id"] == SID


def test_revise_and_speaker_resolution(tmp_path):
    st = SessionStore(str(tmp_path)); st.open(SID, {})
    st.append_final(SID, rec("mic-0", 0, 3000, text="ab"))
    st.append_event(SID, {"type": "revise", "utt_id": "mic-0", "parts": [
        rec("mic-0", 0, 1500, text="a") | {"speaker": "S1"}, rec("mic-1500", 1500, 3000, text="b") | {"speaker": None}]})
    st.append_event(SID, {"type": "speaker", "utt_id": "mic-1500", "speaker": "S2"})
    us = st.utterances(SID)
    assert [u["utt_id"] for u in us] == ["mic-0", "mic-1500"]
    assert [u["text"] for u in us] == ["a", "b"]
    assert us[1]["speaker"] == "S2" and us[0]["revised_from"] == "mic-0"


def test_empty_text_hidden_but_kept_for_dedup(tmp_path):
    st = SessionStore(str(tmp_path)); st.open(SID, {})
    assert st.append_final(SID, rec("mic-0", 0, 1000, text="") | {"dropped": "too short"})
    assert st.utterances(SID) == []
    assert st.append_final(SID, rec("mic-10", 10, 1000)) is False


def test_finals_since(tmp_path):
    st = SessionStore(str(tmp_path)); st.open(SID, {})
    for s, e in [(0, 1000), (1500, 3000), (3500, 5000)]:
        st.append_final(SID, rec(f"mic-{s}", s, e))
    assert [f["end_ms"] for f in st.finals_since(SID, "mic", 2500)] == [3000, 5000]
    assert st.finals_since(SID, "sys", 0) == []


def test_write_audio_with_gap(tmp_path):
    st = SessionStore(str(tmp_path)); st.open(SID, {})
    one = np.full(1600, 7, "<i2")
    st.write_audio(SID, "mic", 0, one)
    st.write_audio(SID, "mic", 3200, one)
    raw = np.fromfile(os.path.join(str(tmp_path), st.open(SID, {}), "mic.raw"), "<i2")
    assert len(raw) == 4800 and (raw[1600:3200] == 0).all() and (raw[:1600] == 7).all()
    wav = st.audio_wav(SID, "mic")
    assert wav[:4] == b"RIFF" and len(wav) == 44 + 4800 * 2


def test_purge_audio_keeps_transcript(tmp_path):
    t = [1_000_000.0]
    st = SessionStore(str(tmp_path), now=lambda: t[0]); st.open(SID, {})
    st.append_final(SID, rec("mic-0", 0, 1000))
    st.write_audio(SID, "mic", 0, np.zeros(160, "<i2"))
    d = os.path.join(str(tmp_path), st.open(SID, {}))
    assert st.purge_audio(14) == 0
    t[0] += 15 * 86400
    assert st.purge_audio(14) == 1
    assert not os.path.exists(os.path.join(d, "mic.raw")) and os.path.exists(os.path.join(d, "transcript.jsonl"))


def test_list_and_summary(tmp_path):
    st = SessionStore(str(tmp_path)); st.open(SID, {})
    st.append_final(SID, rec("mic-0", 0, 1000, text="안녕하세요 " * 20))
    st.append_final(SID, rec("mic-2000", 2000, 9000, text="둘"))
    (item,) = st.list()
    assert item["id"] == SID and item["n_utts"] == 2 and item["duration_ms"] == 9000 and len(item["preview"]) <= 40
    assert st.summary(SID) is None
    st.save_summary(SID, "## 요약\n- a", {"model": "m", "ms": 5})
    assert st.summary(SID).startswith("## 요약") and st.meta(SID)["summary"]["model"] == "m"


def test_update_meta(tmp_path):
    st = SessionStore(str(tmp_path)); st.open(SID, {})
    st.update_meta(SID, {"speakers": {"S1": "김대리"}})
    assert st.meta(SID)["speakers"] == {"S1": "김대리"}


def test_unknown_session(tmp_path):
    with pytest.raises(KeyError):
        SessionStore(str(tmp_path)).meta(SID)
