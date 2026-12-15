"""Per (session, source) state that outlives one client WebSocket: the diarization connection and its timeline.

A browser that reconnects (Wi-Fi switch, network blip) re-sends audio from the last commit point. The ASR side simply
re-transcribes it (the store drops duplicates), but the diarization worker keeps a speaker cache whose speaker
numbering must not reset, so its connection is kept here and only audio it has not seen yet is forwarded.

If the diarization connection itself fails (worker restart, crash) it is reopened in the background with backoff
(RETRY_MIN_S .. RETRY_MAX_S) while the text keeps flowing; labels asked for meanwhile come back unknown at once. A new
connection has a new speaker cache, so its speaker k is numbered k + SPK_STRIDE * epoch (S9.. after the first break):
nobody knows whether they are the people from before. The span without diarization (from the last covered frame to
the first audio of the new connection) is a break: listeners get {"type": "diar_break", ...} and on_break(b) stores it.
Listeners also get {"type": "diar_lost"} when the connection goes and {"type": "diar_ok"} when it is back.
Streams nobody has used for `ttl_s` are closed by reap_live(); snapshot() / get_live(seed=...) carry the epoch and the
last covered ms over to the stream that replaces it (the gateway keeps them in the session meta), so a client back
after a long sleep still gets new speaker numbers and a break."""
import asyncio
import json
import logging
import time

import numpy as np
import websockets

from server.mvp.speakers import SpeakerTimeline

SR = 16000
MAX_FILL = 120             # holes up to this many seconds are sent to the worker as silence
SPK_STRIDE = 8             # speakers per diarization connection (Nemotron 3 Diarization: 8)
RETRY_MIN_S, RETRY_MAX_S = 0.5, 10.0
SEND_TIMEOUT_S = 2.0       # a diarizer that stops reading (hung, socket open) must not block the client's audio path
log = logging.getLogger("gateway.live")


class LiveStream:
    def __init__(self, session: str, source: str):
        self.session, self.source = session, source
        self.timeline = SpeakerTimeline()
        self.url = None
        self.diar_ws = None
        self.reader = None
        self.retry = None
        self.sent = None              # stream samples already given to this connection; None = nothing yet
        self.diar_n = 0               # samples the worker has received (its own clock: spk messages count these)
        self.shifts = [(0, 0)]        # (worker sample, stream - worker samples) from there on; grows at clock jumps
        self.failed = False           # diarization down right now (connect failed or connection died); retrying
        self.epoch = 0                # connections that got audio before the current one
        self.break_from = None        # stream ms where diarization stopped; set until the new connection gets audio
        self.breaks = []
        self.listeners = set()        # async callables(event dict), one per client connection
        self.on_break = None          # callable(break dict): store it (set by the gateway)
        self.closed = False
        self._closing = set()         # background closes of connections given up on
        self.clients = 0
        self.last_seen = time.monotonic()
        self.lock = asyncio.Lock()

    async def ensure_diar(self, url: str) -> bool:
        """Connects unless connected; False (and retrying in the background) if the worker is not reachable. The
        caller tells its own client (the listeners only hear about changes)."""
        self.url = url
        if self.diar_ws is not None:
            return True
        if self.retry is not None and not self.retry.done():
            return False              # reconnecting in the background: do not wait for it
        async with self.lock:
            if self.diar_ws is not None:
                return True
            if await self._connect():
                return True
            self.failed = True
            self._start_retry()
            return False

    async def _connect(self) -> bool:
        try:
            ws = await websockets.connect(self.url, max_size=None, ping_interval=None, open_timeout=3)
            json.loads(await asyncio.wait_for(ws.recv(), 10))          # ready
        except Exception as ex:
            if not self.failed:
                log.warning("diarization worker unavailable (%s): %r", self.url, ex)
            return False
        if self.diar_n > 0:           # the last connection numbered speakers: this one's numbers are not theirs
            self.epoch += 1
        was_down = self.failed
        self.diar_ws, self.failed = ws, False
        self.sent, self.diar_n, self.shifts = None, 0, [(0, 0)]
        self.reader = asyncio.create_task(self._read(ws))
        if was_down:
            log.warning("diarization connection back (%s, %s), epoch %d", self.session[:8], self.source, self.epoch)
            await self._emit({"type": "diar_ok", "source": self.source})
        return True

    async def _retry(self):
        delay = RETRY_MIN_S
        while not self.closed:
            await asyncio.sleep(delay)
            delay = min(RETRY_MAX_S, delay * 2)
            async with self.lock:
                if self.closed or self.diar_ws is not None:
                    return
                if await self._connect() and self.diar_ws is not None:
                    return
                # failed, or the new connection already died while the listeners were told (its _lost could not
                # start another retry while this one runs): keep going

    def _start_retry(self):
        if not self.closed and (self.retry is None or self.retry.done()):
            self.retry = asyncio.create_task(self._retry())

    async def _lost(self, ws):
        """The connection `ws` is gone: mark down, tell the listeners, reconnect in the background."""
        if self.closed or self.diar_ws is not ws:
            return
        self.diar_ws, self.failed = None, True
        if self.diar_n > 0 and self.break_from is None:
            self.break_from = self.timeline.covered_ms
        self._start_retry()
        self._drop(ws)
        await self._emit({"type": "diar_lost", "source": self.source, "stream_ms": self.timeline.covered_ms})

    def _drop(self, ws) -> None:
        """Gives up a connection without waiting: a graceful close first drains the send buffer, which never ends
        when the worker stopped reading (hung) and would block the client's audio path."""
        tr = getattr(ws, "transport", None)
        if tr is not None:
            tr.abort()
            return

        async def close():
            try:
                await asyncio.wait_for(ws.close(), 1.0)
            except Exception:
                pass
        t = asyncio.create_task(close())
        self._closing.add(t)
        t.add_done_callback(self._closing.discard)

    async def _emit(self, ev: dict) -> None:
        for cb in list(self.listeners):
            try:
                await cb(dict(ev))
            except Exception as ex:
                log.warning("live listener failed: %r", ex)

    def _rows(self, probs: list) -> list:
        off = SPK_STRIDE * self.epoch
        return [[0.0] * off + list(p) for p in probs] if off else probs

    async def _read(self, ws):
        try:
            async for m in ws:
                e = json.loads(m)
                if e.get("type") == "spk" and self.diar_ws is ws:
                    self.timeline.add(self.stream_ms(e["from_ms"]), self._rows(e["probs"]))
        except Exception as ex:
            log.warning("diarization connection lost: %r", ex)
        await self._lost(ws)

    async def send_audio(self, pos: int, pcm: np.ndarray) -> None:
        """pcm starts at stream sample `pos`. Already-sent audio is skipped, a hole is filled with silence."""
        ws = self.diar_ws
        if ws is None:
            return
        end = pos + len(pcm)
        if self.sent is None:
            # first audio of this connection (also a stream that starts late: gateway restart, reaped stream): the
            # worker's clock starts here
            self.sent, self.shifts = pos, [(0, pos)]
            if self.break_from is not None:
                b = {"from_ms": self.break_from, "to_ms": max(self.break_from, pos * 1000 // SR), "epoch": self.epoch}
                self.breaks.append(b)
                self.break_from = None
                if self.on_break is not None:
                    try:
                        self.on_break(dict(b))
                    except Exception as ex:
                        log.warning("storing a diarization break failed: %r", ex)
                await self._emit({"type": "diar_break", "source": self.source, **b})
                if self.diar_ws is not ws:
                    return
        if end <= self.sent:
            return
        if pos < self.sent:
            pcm = pcm[self.sent - pos:]
        elif pos > self.sent:
            if pos - self.sent > MAX_FILL * SR:
                # a long outage: the worker's clock jumps instead of feeding minutes of silence
                self.shifts.append((self.diar_n, pos - self.diar_n))
            else:
                pcm = np.concatenate([np.zeros(pos - self.sent, "<i2"), pcm])
        try:
            await asyncio.wait_for(ws.send(np.asarray(pcm, "<i2").tobytes()), SEND_TIMEOUT_S)
        except Exception as ex:
            log.warning("diarization send failed: %r", ex)
            await self._lost(ws)
            return
        if self.diar_ws is ws:
            self.sent = end
            self.diar_n += len(pcm)

    def snapshot(self) -> dict:
        """What a replacement stream needs: the epoch its first connection gets and where diarization stopped."""
        return {"epoch": self.epoch + (1 if self.diar_n > 0 else 0),
                "covered_ms": self.break_from if self.break_from is not None else self.timeline.covered_ms}

    def seed(self, snap) -> None:
        """Continue a reaped stream of the same (session, source): speakers numbered apart, break from its end."""
        try:
            epoch, covered = int(snap["epoch"]), int(snap["covered_ms"])
        except (KeyError, TypeError, ValueError):
            return
        if covered > 0 or epoch > 0:
            self.epoch = max(self.epoch, epoch)
            if covered > 0:
                self.break_from = covered

    def stream_ms(self, worker_ms: int) -> int:
        n = worker_ms * SR // 1000
        delta = next(d for w, d in reversed(self.shifts) if w <= n)
        return worker_ms + delta * 1000 // SR

    async def wait_covered(self, end_ms: int, timeout: float) -> None:
        t_end = time.monotonic() + timeout
        while self.timeline.covered_ms < end_ms and not self.failed and time.monotonic() < t_end:
            await asyncio.sleep(0.05)

    async def close(self):
        self.closed = True
        for t in (self.reader, self.retry):
            if t is not None:
                t.cancel()
        if self.diar_ws is not None:
            try:
                await asyncio.wait_for(self.diar_ws.close(), 2.0)     # the reaper must not hang on a stuck worker
            except Exception:
                self._drop(self.diar_ws)
        self.diar_ws = None


LIVE = {}
_reaper = None


def get_live(session: str, source: str, seed=None) -> LiveStream:
    """seed: a snapshot() of an earlier stream of this (session, source), used only when a new stream is made."""
    global _reaper
    key = (session, source)
    if key not in LIVE:
        LIVE[key] = LiveStream(session, source)
        if seed:
            LIVE[key].seed(seed)
    if _reaper is None or _reaper.done():
        _reaper = asyncio.get_running_loop().create_task(reap_live())
    return LIVE[key]


async def reap_live(ttl_s: float = 120, every_s: float = 10):
    while True:
        await asyncio.sleep(every_s)
        now = time.monotonic()
        for key, ls in list(LIVE.items()):
            if ls.clients <= 0 and now - ls.last_seen > ttl_s:
                del LIVE[key]
                await ls.close()
