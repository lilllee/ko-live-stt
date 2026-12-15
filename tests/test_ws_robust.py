"""Meeting robustness (phase 3, task 6): the stop waits for the last speaker label and confirms all audio was received;
a lost diarization connection reconnects by itself and marks where speaker numbering restarts; client notices (input
stalls) are stored and listed."""
import asyncio
import json

import websockets
from fastapi.testclient import TestClient

from tests.fakes import SR, speech_like
from tests.test_ws_session import collect, finals, send_audio
from tests.test_ws_speakers import diar_factory, got, kind  # noqa: F401  (fixture)

SID = "0123abcd-0000-4000-8000-0000000000dd"
URL = f"?model=fake_asr&session={SID}&diar=1&t0_unix_ms=1800000000000"


def done(msgs):
    return any(m["type"] == "done" for m in msgs)


async def test_done_comes_after_the_last_speaker_label(gateway_url, diar_factory, gateway_module, monkeypatch):
    """The fake diarizer only reports whole 320 ms blocks, so the end of the last utterance is never covered and its
    label waits the full LABEL_WAIT_S. `done` must still come after that label, not right after the final."""
    monkeypatch.setattr(gateway_module, "LABEL_WAIT_S", 1.0)
    diar_factory(lambda ms: 0)
    async with websockets.connect(gateway_url + URL) as ws:
        await send_audio(ws, speech_like(reps=1)[:SR * 3 + 100])     # still inside the utterance
        await ws.send('{"type": "end"}')
        msgs = await collect(ws, done, timeout=8)
    kinds = [m["type"] for m in msgs]
    assert "done" in kinds and "speaker" in kinds
    assert kinds.index("final") < kinds.index("speaker") < kinds.index("done")


async def test_commit_before_done_covers_all_received_audio(gateway_url):
    n = SR * 3 + 100
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}") as ws:
        await send_audio(ws, speech_like(reps=1)[:n])
        await ws.send('{"type": "end"}')
        msgs = await collect(ws, done, timeout=6)
    i = [m["type"] for m in msgs].index("done")
    commits = [m for m in msgs[:i] if m["type"] == "commit"]
    assert commits and commits[-1]["stream_ms"] == n * 1000 // SR


async def test_done_sent_once(gateway_url, diar_factory):
    diar_factory(lambda ms: 0)
    async with websockets.connect(gateway_url + URL) as ws:
        await send_audio(ws, speech_like(reps=2))
        await ws.send('{"type": "end"}')
        msgs = await collect(ws, done, timeout=8)
        msgs += await collect(ws, lambda m: False, timeout=1.0)
    assert len(kind(msgs, "done")) == 1


async def test_diar_reconnects_and_marks_the_break(gateway_url, diar_factory, gateway_module):
    """The diarization connection drops mid-meeting: the gateway reconnects by itself, tells the client where speaker
    continuity is lost, stores that span, and numbers the new connection's speakers apart (S9.. instead of S1..)."""
    d = diar_factory(lambda ms: 0)
    audio = speech_like(reps=1)
    async with websockets.connect(gateway_url + URL) as ws:
        await send_audio(ws, audio, paced=False)
        first = await collect(ws, got("speaker"), timeout=6)
        assert kind(first, "speaker")[0]["speaker"] == "S1"
        d.stats["kill"] = True
        await send_audio(ws, audio[:SR])                        # the diarizer closes at this audio
        lost = await collect(ws, got("diar_lost"), timeout=4)
        assert kind(lost, "diar_lost")
        msgs = []
        for _ in range(30):                                     # keep talking until the reconnect is used
            await send_audio(ws, audio[:SR // 2], paced=True)
            msgs += await collect(ws, lambda m: False, timeout=0.05)
            if kind(msgs, "diar_break"):
                break
        await send_audio(ws, audio)
        msgs += await collect(ws, lambda m: any(x["type"] == "speaker" and x["speaker"] for x in m), timeout=8)
    assert d.stats["connections"] == 2
    (b,) = kind(msgs, "diar_break")
    assert b["source"] == "mic" and b["from_ms"] < b["to_ms"]
    assert b["from_unix_ms"] == 1_800_000_000_000 + b["from_ms"]
    assert "S9" in [m["speaker"] for m in kind(msgs, "speaker")]
    (n,) = gateway_module.STORE.events(SID, "notice")
    assert n["kind"] == "diar_break" and n["from_ms"] == b["from_ms"] and n["to_ms"] == b["to_ms"]


async def test_late_diar_worker_is_picked_up(gateway_url, diar_factory, gateway_module, monkeypatch):
    """No diarizer when the meeting starts (service restarting): text flows, the client is told, and labels start
    once the worker is up, without a break (nothing was numbered before)."""
    from common import registry
    from tests.fakes import free_port
    port = free_port()
    monkeypatch.setitem(registry.DIAR, "port", port)
    audio = speech_like(reps=1)
    async with websockets.connect(gateway_url + URL) as ws:
        msgs = await collect(ws, got("diar_lost"), timeout=4)
        assert kind(msgs, "diar_lost")
        from tests.fakes import start_fake_diar
        srv = start_fake_diar(port, lambda ms: 1)
        try:
            for _ in range(40):
                await send_audio(ws, audio[:SR // 2], paced=True)
                msgs += await collect(ws, lambda m: False, timeout=0.05)
                if kind(msgs, "diar_ok"):
                    break
            await send_audio(ws, audio)
            msgs += await collect(ws, lambda m: any(x["type"] == "speaker" and x["speaker"] for x in m), timeout=8)
        finally:
            srv.stop()
    assert kind(msgs, "diar_ok") and not kind(msgs, "diar_break")
    assert "S2" in [m["speaker"] for m in kind(msgs, "speaker")]
    assert gateway_module.STORE.events(SID, "notice") == []


async def test_client_notice_is_stored(gateway_url, gateway_module):
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}") as ws:
        await ws.send('{"type": "notice", "kind": "input_stall", "from_unix_ms": 1800000005000, '
                      '"to_unix_ms": 1800000065000}')
        await ws.send('{"type": "notice", "kind": "anything", "from_unix_ms": 1, "to_unix_ms": 2}')
        await ws.send('{"type": "end"}')
        await collect(ws, done, timeout=4)
    await asyncio.sleep(0.1)
    (n,) = gateway_module.STORE.events(SID, "notice")
    assert (n["kind"], n["source"], n["from_unix_ms"], n["to_unix_ms"]) == \
        ("input_stall", "mic", 1_800_000_005_000, 1_800_000_065_000)


def test_notices_in_session_api_and_export(gateway_module):
    st = gateway_module.STORE
    st.open(SID, {"model": "fake_asr"})
    st.append_final(SID, {"utt_id": "mic-0", "source": "mic", "start_ms": 0, "end_ms": 1000,
                          "start_unix_ms": 1_800_000_000_000, "text": "앞 발언", "speaker": "S1"})
    st.append_final(SID, {"utt_id": "mic-90000", "source": "mic", "start_ms": 90000, "end_ms": 91000,
                          "start_unix_ms": 1_800_000_090_000, "text": "뒤 발언", "speaker": "S9"})
    st.append_event(SID, {"type": "notice", "kind": "input_stall", "source": "mic",
                          "from_unix_ms": 1_800_000_005_000, "to_unix_ms": 1_800_000_065_000})
    st.append_event(SID, {"type": "notice", "kind": "diar_break", "source": "mic", "from_ms": 70000, "to_ms": 80000,
                          "from_unix_ms": 1_800_000_070_000, "to_unix_ms": 1_800_000_080_000})
    with TestClient(gateway_module.app) as c:
        j = c.get(f"/api/sessions/{SID}").json()
        assert [n["kind"] for n in j["notices"]] == ["input_stall", "diar_break"]
        assert j["notices"][0]["from_unix_ms"] == 1_800_000_005_000
        assert [n["kind"] for n in c.get(f"/api/sessions/{SID}/export?fmt=json").json()["notices"]] == \
            ["input_stall", "diar_break"]
        lines = c.get(f"/api/sessions/{SID}/export?fmt=txt").text.splitlines()
        assert "앞 발언" in lines[0] and "입력 끊김 60초" in lines[1] and "화자 구분 끊김" in lines[2] \
            and "뒤 발언" in lines[3]
        assert c.put(f"/api/sessions/{SID}/speakers", json={"S9": "박과장"}).json()["speakers"]["S9"] == "박과장"


def test_mean_probs_with_rows_of_different_width():
    """Rows after a diarizer reconnect are wider (the new speakers sit after the old ones)."""
    from server.mvp.speakers import SpeakerTimeline
    tl = SpeakerTimeline()
    tl.add(0, [[1.0, 0.0]])
    tl.add(80, [[0.0, 0.0, 1.0, 0.0]])
    tl.add(160, [[0.0, 0.0, 1.0, 0.0]])
    m = tl.mean_probs(0, 240)
    assert len(m) == 4 and abs(m[0] - 1 / 3) < 1e-9 and abs(m[2] - 2 / 3) < 1e-9


# ---- review fixes (2026-12-14)

async def test_resend_of_an_already_stored_last_utterance_still_ends(gateway_url):
    """다시 보내기 after the first attempt reached the server: the re-transcribed last final is a duplicate of the stored
    one; the stop must still get its covering commit and `done` (not loop on 'unsent')."""
    audio = speech_like(reps=1)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}") as ws:
        await send_audio(ws, audio)
        await ws.send('{"type": "end"}')
        assert done(await collect(ws, done, timeout=6))
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&offset_ms=0") as ws:
        await send_audio(ws, audio)
        await ws.send('{"type": "end"}')
        msgs = await collect(ws, done, timeout=6)
    assert done(msgs)
    i = [m["type"] for m in msgs].index("done")
    assert [m for m in msgs[:i] if m["type"] == "commit"][-1]["stream_ms"] == len(audio) * 1000 // SR


async def test_all_audio_committed_once_the_last_final_is_in_even_if_its_label_is_slow(gateway_url, diar_factory,
                                                                                        gateway_module, monkeypatch):
    """The client's wait can run out while the last label is still pending: by then the commit must already cover
    every received sample, so the page reports unconfirmed labels, not undelivered audio."""
    monkeypatch.setattr(gateway_module, "LABEL_WAIT_S", 1.5)
    diar_factory(lambda ms: 0)
    n = SR * 3 + 100
    async with websockets.connect(gateway_url + URL) as ws:
        await send_audio(ws, speech_like(reps=1)[:n])
        await ws.send('{"type": "end"}')
        msgs = await collect(ws, got("final"), timeout=6)
        msgs += await collect(ws, got("commit", len(kind(msgs, "commit")) + 1), timeout=1)
    assert not kind(msgs, "speaker") and not done(msgs)
    assert kind(msgs, "commit")[-1]["stream_ms"] == n * 1000 // SR


async def test_input_stall_notice_sits_on_the_stream_clock_and_is_stored_once(gateway_url, gateway_module):
    """Wall times are for display; the stream position (where the gap sits in the audio) orders it among the
    utterances, whose times are t0 + stream position. A notice re-sent after a reconnect is stored once; malformed
    notices are ignored without dropping the connection."""
    n = '{"type": "notice", "kind": "input_stall", "from_unix_ms": 1800000600000, "to_unix_ms": 1800001200000, ' \
        '"stream_ms": 600000}'
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&t0_unix_ms=1800000000000") as ws:
        await ws.send(n)
        await ws.send('{"type": "notice", "kind": "input_stall", "from_unix_ms": 1e999, "to_unix_ms": 1}')
        await ws.send('{"type": "notice", "kind": ["input_stall"], "from_unix_ms": 1, "to_unix_ms": 2}')
        await ws.send('{"type": "notice", "kind": "input_stall", "from_unix_ms": 1, "to_unix_ms": 2, "stream_ms": "x"}')
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&t0_unix_ms=1800000000000") as ws:
        await ws.send(n)
        await ws.send('{"type": "end"}')
        assert done(await collect(ws, done, timeout=4))
    await asyncio.sleep(0.1)
    (s,) = gateway_module.STORE.events(SID, "notice")
    assert (s["from_unix_ms"], s["to_unix_ms"], s["at_ms"], s["at_unix_ms"]) == \
        (1_800_000_600_000, 1_800_001_200_000, 600000, 1_800_000_600_000)


async def test_speaker_numbers_stay_apart_after_the_live_stream_was_reaped(gateway_url, diar_factory, gateway_module):
    """A laptop asleep for minutes: the client is gone long enough for the gateway to drop the stream's diarization
    state. The next connection must still number speakers apart (S9..) and record the break."""
    from server.mvp import live as live_mod
    d = diar_factory(lambda ms: 0)
    audio = speech_like(reps=1)
    async with websockets.connect(gateway_url + URL) as ws:
        await send_audio(ws, audio)
        assert kind(await collect(ws, got("speaker"), timeout=6), "speaker")[0]["speaker"] == "S1"
    await asyncio.sleep(0.2)
    live_mod.LIVE.clear()                                       # reaped (ttl passed without a client)
    off = len(audio) * 1000 // SR + 60000
    async with websockets.connect(gateway_url + URL + f"&offset_ms={off}") as ws:
        await send_audio(ws, audio)
        msgs = await collect(ws, lambda m: any(x["type"] == "speaker" and x["speaker"] for x in m), timeout=8)
    assert d.stats["connections"] == 2
    assert [m["speaker"] for m in kind(msgs, "speaker") if m["speaker"]] == ["S9"]
    (b,) = kind(msgs, "diar_break")
    assert b["to_ms"] == off and 0 < b["from_ms"] <= len(audio) * 1000 // SR
    assert [n["kind"] for n in gateway_module.STORE.events(SID, "notice")] == ["diar_break"]


async def test_hung_diarizer_does_not_stop_the_audio_path():
    """A diarizer that keeps its socket open but stops reading: a send that does not finish in time counts as a lost
    connection instead of blocking the client's receive loop (and with it the text)."""
    import numpy as np
    from server.mvp import live as live_mod

    class Hung:                 # stopped reading: send waits forever, and so does a graceful close (drain first)
        async def send(self, _):
            await asyncio.sleep(3600)

        async def close(self):
            await asyncio.sleep(3600)
    ls = live_mod.LiveStream("s", "mic")
    ls.url = "ws://127.0.0.1:9/ws"
    ls.diar_ws = Hung()
    t = asyncio.get_running_loop().time()
    await ls.send_audio(0, np.zeros(1600, "<i2"))
    assert asyncio.get_running_loop().time() - t < live_mod.SEND_TIMEOUT_S + 1
    assert ls.failed and ls.diar_ws is None
    await ls.close()


def test_gap_without_reference_utterance_sorts_by_meeting_start(gateway_module):
    st = gateway_module.STORE
    st.open(SID, {"model": "fake_asr"})
    c = st.meta(SID)["created_unix_ms"]
    st.append_final(SID, {"utt_id": "mic-0", "source": "mic", "start_ms": 0, "end_ms": 1000, "start_unix_ms": c,
                          "text": "처음", "speaker": "S1"})
    st.append_final(SID, {"utt_id": "mic-9000", "source": "mic", "start_ms": 9000, "end_ms": 9500,
                          "start_unix_ms": c + 9000, "text": "나중", "speaker": "S1"})
    st.append_event(SID, {"type": "gap", "source": "sys", "from_ms": 4000, "to_ms": 6000})
    with TestClient(gateway_module.app) as cl:
        lines = cl.get(f"/api/sessions/{SID}/export?fmt=txt").text.splitlines()
        assert "처음" in lines[0] and "누락 구간" in lines[1] and "나중" in lines[2]
        assert cl.put(f"/api/sessions/{SID}/speakers", json={"S104": "a"}).status_code == 200


async def test_hung_real_diarizer_connection_is_given_up_without_blocking():
    """Same with a real connection: the worker sends `ready`, then stops reading. Noise does not compress, so the
    socket buffers fill; once a send times out, the connection is dropped without the graceful close (which would
    wait for the full buffer to drain) and later audio returns at once."""
    import json
    import time
    import numpy as np
    import websockets.asyncio.server as wss
    from server.mvp import live as live_mod
    from tests.fakes import free_port

    async def handler(w):
        await w.send(json.dumps({"type": "ready"}))
        w.transport.pause_reading()
        await asyncio.sleep(8)
    port = free_port()
    async with wss.serve(handler, "127.0.0.1", port, max_size=None):
        ls = live_mod.LiveStream("s", "mic")
        assert await ls.ensure_diar(f"ws://127.0.0.1:{port}/ws")
        rng = np.random.default_rng(0)
        t_end, pos = time.monotonic() + 40, 0
        while not ls.failed and time.monotonic() < t_end:
            pcm = rng.integers(-30000, 30000, SR, dtype=np.int16)
            await asyncio.wait_for(ls.send_audio(pos, pcm), live_mod.SEND_TIMEOUT_S + 1)   # fails, not hangs
            pos += SR
        assert ls.failed
        await asyncio.wait_for(ls.send_audio(pos, np.zeros(SR, "<i2")), 0.5)
        await asyncio.wait_for(ls.close(), 3)


# ---- Timeline across a capture gap. Utterance times are t0 + stream position, and the stream only advances while
# audio arrives, so audio the browser never captured (suspended context, sleep) pulled every later utterance earlier
# by the gap. The page measures the gap on the audio clock and reports it as gap_ms (a busy page that delivers late
# but loses nothing reports none); the gateway adds every gap at or before an utterance's stream position.
T0 = 1_800_000_000_000


def stall(at_ms, gap_ms, wall_ms):
    return json.dumps({"type": "notice", "kind": "input_stall", "from_unix_ms": wall_ms - gap_ms, "to_unix_ms": wall_ms,
                       "stream_ms": at_ms, "gap_ms": gap_ms})


async def test_a_capture_gap_moves_later_utterances_by_its_length(gateway_url, gateway_module):
    audio = speech_like(reps=2)                  # utterances start near 1.5 s and 6 s of stream
    cut = int(4.5 * SR)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&t0_unix_ms={T0}") as ws:
        await send_audio(ws, audio[:cut])
        await ws.send(stall(4500, 5000, T0 + 9500))
        await send_audio(ws, audio[cut:])
        await ws.send('{"type": "end"}')
        msgs = await collect(ws, done, timeout=8)
    f1, f2 = finals(msgs)
    assert f1["start_unix_ms"] == T0 + f1["start_ms"] and not f1.get("gap_before_ms")
    assert f2["gap_before_ms"] == 5000
    assert f2["start_unix_ms"] == T0 + f2["start_ms"] + 5000 and f2["end_unix_ms"] == T0 + f2["end_ms"] + 5000
    await asyncio.sleep(0.1)
    stored = {u["utt_id"]: u for u in gateway_module.STORE.utterances(SID)}
    assert stored[f2["utt_id"]]["start_unix_ms"] == f2["start_unix_ms"]
    assert stored[f2["utt_id"]]["gap_before_ms"] == 5000
    (n,) = gateway_module.STORE.events(SID, "notice")
    # the note sits where the audio stopped: on the clock of what came before it, not shifted by itself
    assert (n["at_ms"], n["at_unix_ms"], n["gap_ms"]) == (4500, T0 + 4500, 5000)


async def test_gaps_reported_on_an_earlier_connection_still_count(gateway_url, gateway_module):
    audio = speech_like(reps=1)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&t0_unix_ms={T0}") as ws:
        await ws.send(stall(0, 2000, T0 + 2000))     # a gap before anything was spoken
        await ws.send(stall(0, 3000, T0 + 6000))     # and another one at the same place
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&t0_unix_ms={T0}") as ws:
        await send_audio(ws, audio)
        await ws.send('{"type": "end"}')
        (f,) = finals(await collect(ws, done, timeout=8))
    assert f["gap_before_ms"] == 5000 and f["start_unix_ms"] == T0 + f["start_ms"] + 5000


async def test_bad_gap_values_are_ignored_and_old_notices_shift_nothing(gateway_url, gateway_module):
    audio = speech_like(reps=1)
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&t0_unix_ms={T0}") as ws:
        for bad in (-5, "x", 1e999, 10 ** 12):
            await ws.send(json.dumps({"type": "notice", "kind": "input_stall", "from_unix_ms": T0 + 1,
                                      "to_unix_ms": T0 + 2, "stream_ms": 0, "gap_ms": bad}).replace("Infinity", "1e999"))
        # a notice without gap_ms (no audio-clock measurement, e.g. stopped while the input was gone) shifts nothing
        await ws.send(json.dumps({"type": "notice", "kind": "input_stall", "from_unix_ms": T0 + 10,
                                  "to_unix_ms": T0 + 4000, "stream_ms": 0}))
        await send_audio(ws, audio)
        await ws.send('{"type": "end"}')
        (f,) = finals(await collect(ws, done, timeout=8))
    assert not f.get("gap_before_ms") and f["start_unix_ms"] == T0 + f["start_ms"]
    await asyncio.sleep(0.1)
    ns = gateway_module.STORE.events(SID, "notice")
    assert len(ns) == 1 and "gap_ms" not in ns[0]


def test_a_measured_gap_is_exported_with_its_length(gateway_module):
    """The page measured 5 s of lost audio inside a 9 s wall-clock stall (the rest was a busy page catching up): the
    export says 5 s and carries gap_ms."""
    st = gateway_module.STORE
    st.open(SID, {"model": "fake_asr"})
    st.append_event(SID, {"type": "notice", "kind": "input_stall", "source": "mic", "from_unix_ms": T0 + 1000,
                          "to_unix_ms": T0 + 10000, "at_ms": 1000, "at_unix_ms": T0 + 1000, "gap_ms": 5000})
    with TestClient(gateway_module.app) as c:
        assert c.get(f"/api/sessions/{SID}").json()["notices"][0]["gap_ms"] == 5000
        assert "입력 끊김 5초" in c.get(f"/api/sessions/{SID}/export?fmt=txt").text


async def test_lost_audio_lines_and_bad_positions_use_the_corrected_clock(gateway_url, gateway_module):
    """Audio lost in a long disconnect (a `gap` the client reports) after a capture gap is placed on the same clock as
    the utterances; a notice with a negative stream position is ignored."""
    async with websockets.connect(gateway_url + f"?model=fake_asr&session={SID}&t0_unix_ms={T0}") as ws:
        await ws.send(stall(0, 5000, T0 + 5000))
        await ws.send(stall(-100, 7000, T0 + 9000))
        await ws.send(json.dumps({"type": "gap", "from_ms": 1000, "to_ms": 3000}))
    await asyncio.sleep(0.1)
    (g,) = gateway_module.STORE.events(SID, "gap")
    assert (g["from_unix_ms"], g["to_unix_ms"]) == (T0 + 6000, T0 + 8000)
    assert len(gateway_module.STORE.events(SID, "notice")) == 1
    with TestClient(gateway_module.app) as c:
        assert c.get(f"/api/sessions/{SID}").json()["gaps"][0]["from_unix_ms"] == T0 + 6000
