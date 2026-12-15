// Reconnecting audio stream to the gateway (/ws?session=...). No DOM access: node tests import this file.
//
// The client keeps every 16 kHz sample after the server's last {"type":"commit","stream_ms"} (at most maxMs).
// When the socket drops unexpectedly it reconnects with backoff and offset_ms = start of that buffer, re-sends the
// buffer in one go, then continues live. The server re-transcribes what it lost and drops duplicates.

const SR = 16000;

export class ResendBuffer {
  constructor(maxMs = 120000, sr = SR) {
    this.max = Math.round(maxMs * sr / 1000);
    this.sr = sr;
    this.chunks = [];          // Int16Array pieces, oldest first
    this.start = 0;            // stream sample index of the first held sample
    this.len = 0;              // held samples
    this.gaps = [];
  }
  get startMs() { return Math.round(this.start * 1000 / this.sr); }
  get endMs() { return Math.round((this.start + this.len) * 1000 / this.sr); }
  push(pcm) {
    this.chunks.push(pcm); this.len += pcm.length;
    if (this.len > this.max) {
      const from = this.startMs;
      this._drop(this.len - this.max);
      this.gaps.push({from_ms: from, to_ms: this.startMs});
    }
  }
  commit(ms) {
    const s = Math.round(ms * this.sr / 1000);
    if (s > this.start) this._drop(Math.min(s - this.start, this.len));
  }
  _drop(n) {
    let left = n;
    while (left > 0 && this.chunks.length) {
      const c = this.chunks[0];
      if (c.length <= left) { this.chunks.shift(); left -= c.length; }
      else { this.chunks[0] = c.subarray(left); left = 0; }
    }
    this.len -= n; this.start += n;
  }
  slice(fromMs) {
    const skip = Math.max(0, Math.round(fromMs * this.sr / 1000) - this.start);
    const out = new Int16Array(Math.max(0, this.len - skip));
    let pos = 0, k = skip;
    for (const c of this.chunks) {
      if (k >= c.length) { k -= c.length; continue; }
      const part = c.subarray(k); out.set(part, pos); pos += part.length; k = 0;
    }
    return out;
  }
  takeGaps() { const g = this.gaps; this.gaps = []; return g; }
}

export class Backoff {
  constructor(minMs = 500, factor = 1.3, maxMs = 10000, stableMs = 5000) {
    Object.assign(this, {minMs, factor, maxMs, stableMs}); this.n = 0; this.openedAt = null;
  }
  next() { const d = Math.min(this.maxMs, Math.round(this.minMs * Math.pow(this.factor, this.n))); this.n++; return d; }
  opened(t) { this.openedAt = t; }
  closed(t) { if (this.openedAt !== null && t - this.openedAt >= this.stableMs) this.n = 0; this.openedAt = null; }
}

// One audio source (mic / sys / ...) of one session.
//   new SourceStream({base, params, onMessage, onState})   base = "wss://host/ws", params = {model, session, source, ...}
//   start(); pushAudio(int16); stop()      onState(state, info): "connecting" | "open" | "reconnecting" | "closed"
export class SourceStream {
  constructor({base, params, onMessage, onState, maxMs = 120000, now = () => Date.now()}) {
    Object.assign(this, {base, params, onMessage, onState: onState || (() => {}), now});
    this.buf = new ResendBuffer(maxMs);
    this.backoff = new Backoff();
    this.ws = null; this.stopped = false; this.timer = null; this.reconnects = 0;
    this.unsentGaps = [];      // overflow gaps (always while offline) are sent when the socket opens again
    this.notices = [];         // notices of this stream: sent at once and again on every later connection (the
                               // server keeps one of each); a socket that died while the laptop slept loses them
    this.ending = false;       // stop() in progress: reconnects continue until the server confirms or time runs out
    this.endSent = false;
    this.unsentMs = 0;         // after stop(): audio the server has not confirmed (not covered by its last commit)
    this._finish = null;
  }
  url(offsetMs) {
    const q = new URLSearchParams({...this.params, offset_ms: String(offsetMs)});
    return `${this.base}?${q}`;
  }
  start() { this._connect(0); }
  _connect(offsetMs) {
    this.onState(this.reconnects ? "reconnecting" : "connecting", {bufferedMs: this.buf.endMs - this.buf.startMs});
    const ws = new WebSocket(this.url(offsetMs));
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    ws.onopen = () => {
      this.backoff.opened(this.now());
      // re-send everything the server has not committed, synchronously (no live frame can slip in between)
      for (const g of this.unsentGaps.splice(0)) ws.send(JSON.stringify({type: "gap", ...g}));   // lost while offline
      for (const n of this.notices) ws.send(JSON.stringify(n));
      const pending = this.buf.slice(offsetMs);
      for (let i = 0; i < pending.length; i += SR) ws.send(pending.subarray(i, i + SR));
      ws.send(JSON.stringify({type: "live"}));
      this.onState("open", {});
      if (this.ending) this._sendEnd(ws);
    };
    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.type === "commit") this.buf.commit(m.stream_ms);
      if (m.type === "done" && this._finish) this._finish("done");
      this.onMessage(m);
    };
    ws.onclose = () => {
      this.backoff.closed(this.now());
      if (this.ws !== ws) return;
      this.ws = null;
      if (this.stopped) { this.onState("closed", {}); return; }
      this.reconnects++;
      const d = this.backoff.next();
      this.onState("reconnecting", {bufferedMs: this.buf.endMs - this.buf.startMs, inMs: d});
      this.timer = setTimeout(() => { this.timer = null; if (!this.stopped) this._connect(this.buf.startMs); }, d);
    };
    ws.onerror = () => {};
  }
  pushAudio(pcm) {
    if (this.ending || this.stopped) return;   // a frame queued when stop was pressed would arrive after `end`
    this.buf.push(pcm);
    for (const g of this.buf.takeGaps()) {
      this.onMessage({type: "gap", ...g, local: true});
      if (this.ws && this.ws.readyState === 1) this.ws.send(JSON.stringify({type: "gap", ...g}));
      else this.unsentGaps.push(g);
    }
    if (this.ws && this.ws.readyState === 1) this.ws.send(pcm);
  }
  notice(obj) {
    this.notices.push(obj);
    if (this.ws && this.ws.readyState === 1) this.ws.send(JSON.stringify(obj));
  }
  _sendEnd(ws) { this.endSent = true; ws.send(JSON.stringify({type: "end"})); }
  // Graceful end: the server closes the last utterance and sends `done` once every final (and its speaker label) is
  // out. While the connection is down, ending keeps reconnecting: the held audio is re-sent first, then `end`.
  // Resolves "done" | "timeout" (connected, no `done` in waitMs) | "offline" (no connection in waitMs). unsentMs is
  // then the held audio the server's commits do not cover (0 = everything confirmed received). Calling stop() again
  // after a failure retries from the held audio.
  stop(waitMs = 30000) {
    this.ending = true; this.endSent = false; this.stopped = false;
    return new Promise((resolve) => {
      const finish = (how) => {
        if (this._finish !== finish) return;
        this._finish = null; clearTimeout(t);
        this.ending = false; this.stopped = true;
        if (this.timer) { clearTimeout(this.timer); this.timer = null; }
        this.unsentMs = this.buf.endMs - this.buf.startMs;
        const ws = this.ws; this.ws = null;
        if (ws) { try { ws.close(); } catch (e) {} }
        this.onState("closed", {unsentMs: this.unsentMs});
        resolve(how);
      };
      const t = setTimeout(() => finish(this.endSent ? "timeout" : "offline"), waitMs);
      this._finish = finish;
      if (this.ws && this.ws.readyState === 1) this._sendEnd(this.ws);
      else if (!this.ws && !this.timer) this._connect(this.buf.startMs);       // retry after an earlier failure
      // otherwise connecting or waiting to reconnect: onopen sends the end
    });
  }
  // test hook: drop the socket as if the network went away
  dropForTest() { if (this.ws) this.ws.close(); }
}

// Microphone input watchdog. Silence still delivers frames (zeros / room noise); a laptop going to sleep, a locked
// screen or a removed device delivers none. frame(t) per captured chunk, tick(t) every second or so.
//   tick -> {type: "stalled", since} once, when no frame came for stallMs
//   frame -> {type: "resumed", from, to, gapMs} on the first frame after a stall (or after >= stallMs without one)
export class InputWatch {
  constructor({stallMs = 3000} = {}) { this.stallMs = stallMs; this.last = null; this.stalled = false; }
  frame(t = Date.now()) {
    let ev = null;
    // stalled by tick, or a gap the ticks never saw (a sleeping laptop stops the timers as well)
    if (this.stalled || (this.last !== null && t - this.last >= this.stallMs))
      ev = {type: "resumed", from: this.last, to: t, gapMs: t - this.last};
    this.stalled = false; this.last = t;
    return ev;
  }
  // the gap still going on at t (the meeting is stopped during a stall), as frame() would report it; else null
  open(t = Date.now()) {
    if (this.last === null || !(this.stalled || t - this.last >= this.stallMs)) return null;
    return {type: "resumed", from: this.last, to: t, gapMs: t - this.last};
  }
  tick(t = Date.now()) {
    if (this.last === null || this.stalled || t - this.last < this.stallMs) return null;
    this.stalled = true;
    return {type: "stalled", since: this.last};
  }
}

// Capture gaps on the audio clock. The worklet stamps every block with its AudioContext frame and the wall clock
// read on the audio thread (capture.js); offset = stamp - frame time. Audio that was never captured (suspended
// context, sleep) leaves the frame count behind: the offset jumps and stays up by the gap. A busy page delays the
// messages but not the audio-thread stamps; if blocks still arrive stamped late and then catch up (an audio-thread
// hiccup, or no worklet stamp), the offset falls back and nothing is reported. Measured in headless Chromium
// (scripts/capture_clock_probe.py --page): a 4 s main-thread block -> no gap, a 5 s suspended context -> ~5 s.
// A stopped or unplugged track keeps delivering (silent) blocks, so it is not seen here (track ended/mute events).
// A wall-clock step (NTP after waking) of minGapMs or more looks like a gap: known limit.
// push(t, frame, n) per block -> {gapMs, at, posMs} once a gap is confirmed (offset stayed up for confirmMs);
// at = stamp of the first block after it, posMs = audio received before it (the stream position of the gap).
// flush() confirms a gap still pending (the meeting stopped right after it).
export class CaptureClock {
  constructor({sr, minGapMs = 500, confirmMs = 200, jitterMs = 50, leak = 0.001} = {}) {
    Object.assign(this, {sr, minGapMs, confirmMs, jitterMs, leak});
    this.base = null; this.lastT = null; this.lastF = null; this.got = 0; this.cand = null;
  }
  _close() {
    const c = this.cand; this.cand = null; this.base = c.min;
    return {gapMs: c.min - c.base, at: c.at, posMs: c.posMs};
  }
  flush() { return this.cand ? this._close() : null; }
  push(t, frame, n = 128) {
    const off = t - frame / this.sr * 1000;
    let ev = null;
    if (this.base === null) this.base = off;
    else {
      const jump = (t - this.lastT) - (frame - this.lastF) / this.sr * 1000;
      const c = this.cand;
      if (c && jump >= this.minGapMs) ev = this._close();          // another gap before this one was confirmed
      else if (c && off - c.base < this.minGapMs) this.cand = null; // late delivery that caught up: nothing lost
      else if (c) {
        c.min = Math.min(c.min, off);
        if (off < c.ref - this.jitterMs) { c.ref = off; c.since = t; } // still draining a backlog
        else if (t - c.since >= this.confirmMs) ev = this._close();
      }
      // baseline: the lowest offset, allowed to creep up slowly (audio and wall clocks drift apart by ppm); the
      // creep is capped per block so a long gap does not lift it
      if (!this.cand) this.base = Math.min(off, this.base + Math.min(t - this.lastT, 100) * this.leak);
      if (!this.cand && jump >= this.minGapMs && off - this.base >= this.minGapMs)
        this.cand = {base: this.base, min: off, ref: off, since: t, at: t, posMs: this.got / this.sr * 1000};
    }
    this.lastT = t; this.lastF = frame; this.got += n;
    return ev;
  }
}
