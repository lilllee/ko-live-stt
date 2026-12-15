import test from "node:test";
import assert from "node:assert/strict";
import { ResendBuffer, Backoff, SourceStream, InputWatch } from "../../server/static/mvp/stream.js";

const ms = (n) => new Int16Array(n * 16);           // n milliseconds of 16 kHz audio

test("ResendBuffer keeps since commit", () => {
  const b = new ResendBuffer(120000);
  b.push(ms(1000)); b.push(ms(2000));
  assert.equal(b.startMs, 0); assert.equal(b.endMs, 3000);
  b.commit(1000);
  assert.equal(b.startMs, 1000);
  assert.equal(b.slice(1000).length, 32000);
  assert.equal(b.slice(2500).length, 8000);
  b.commit(500);                                      // commits never move backwards
  assert.equal(b.startMs, 1000);
});

test("ResendBuffer slice keeps sample values", () => {
  const b = new ResendBuffer();
  const a = new Int16Array(32); a[16] = 7;
  b.push(a);
  assert.equal(b.slice(1)[0], 7);
});

test("ResendBuffer overflow reports gap", () => {
  const b = new ResendBuffer(1000);
  b.push(ms(1500));
  assert.equal(b.startMs, 500); assert.equal(b.endMs, 1500);
  assert.deepEqual(b.takeGaps(), [{from_ms: 0, to_ms: 500}]);
  assert.deepEqual(b.takeGaps(), []);
});

test("ResendBuffer commit beyond end empties it", () => {
  const b = new ResendBuffer();
  b.push(ms(100)); b.commit(5000);
  assert.equal(b.startMs, 100); assert.equal(b.slice(0).length, 0);
});

test("Backoff sequence and reset", () => {
  const k = new Backoff();
  assert.deepEqual([k.next(), k.next(), k.next()], [500, 650, 845]);
  for (let i = 0; i < 30; i++) k.next();
  assert.equal(k.next(), 10000);
  k.opened(0); k.closed(6000);
  assert.equal(k.next(), 500);
  k.opened(0); k.closed(1000);
  assert.equal(k.next(), 650);
});

test("SourceStream sends overflow gaps that happened while disconnected once it reconnects", () => {
  const sent = [];
  class FakeWS {
    constructor(url) { this.url = url; this.readyState = 0; FakeWS.last = this; }
    send(d) { sent.push(d); }
    close() {}
  }
  globalThis.WebSocket = FakeWS;
  const s = new SourceStream({base: "ws://x/ws", params: {session: "s"}, onMessage: () => {}, maxMs: 1000});
  s.start();
  s.pushAudio(ms(1500));                               // overflows while CONNECTING
  FakeWS.last.readyState = 1; FakeWS.last.onopen();
  const gaps = sent.filter((d) => typeof d === "string" && JSON.parse(d).type === "gap").map((d) => JSON.parse(d));
  assert.deepEqual(gaps, [{type: "gap", from_ms: 0, to_ms: 500}]);
});

test("SourceStream.stop closes on the server's done and resolves", async () => {
  let closed = 0;
  class FakeWS {
    constructor(url) { this.url = url; this.readyState = 0; FakeWS.last = this; }
    send() {}
    close() { closed++; this.readyState = 3; }
  }
  globalThis.WebSocket = FakeWS;
  const s = new SourceStream({base: "ws://x/ws", params: {session: "s"}, onMessage: () => {}});
  s.start();
  FakeWS.last.readyState = 1; FakeWS.last.onopen();
  const p = s.stop(30000);
  assert.equal(closed, 0);                                 // still waiting for the last final
  FakeWS.last.onmessage({data: JSON.stringify({type: "done"})});
  assert.equal(await p, "done");
  assert.equal(closed, 1);
});

test("SourceStream.stop gives up after waitMs", async () => {
  class FakeWS {
    constructor() { this.readyState = 0; FakeWS.last = this; }
    send() {}
    close() { this.readyState = 3; }
  }
  globalThis.WebSocket = FakeWS;
  const s = new SourceStream({base: "ws://x/ws", params: {session: "s"}, onMessage: () => {}});
  s.start();
  FakeWS.last.readyState = 1; FakeWS.last.onopen();
  assert.equal(await s.stop(30), "timeout");
});

// ---- ending a meeting while the connection is down (phase-3 task 6)

function fakeSockets() {
  const all = [];
  class FakeWS {
    constructor(url) { this.url = url; this.readyState = 0; this.sent = []; all.push(this); }
    send(d) { this.sent.push(d); }
    close() { this.readyState = 3; }
    open() { this.readyState = 1; this.onopen(); }
    msg(m) { this.onmessage({data: JSON.stringify(m)}); }
    drop() { this.readyState = 3; this.onclose(); }
  }
  globalThis.WebSocket = FakeWS;
  return all;
}
const texts = (ws) => ws.sent.filter((d) => typeof d === "string").map((d) => JSON.parse(d).type);
const audioMs = (ws) => ws.sent.filter((d) => typeof d !== "string").reduce((n, d) => n + d.length, 0) / 16;

test("stop while reconnecting waits for the connection, re-sends the buffer, then ends", async () => {
  const all = fakeSockets();
  const s = new SourceStream({base: "ws://x/ws", params: {session: "s"}, onMessage: () => {}});
  s.start(); all[0].open();
  s.pushAudio(ms(2000));
  all[0].drop();                                         // network gone; a reconnect is scheduled
  const p = s.stop(5000);
  await new Promise((r) => setTimeout(r, 700));          // backoff 500 ms
  assert.equal(all.length, 2);
  all[1].open();
  assert.equal(audioMs(all[1]), 2000);                   // everything uncommitted went again
  assert.deepEqual(texts(all[1]), ["live", "end"]);
  all[1].msg({type: "commit", stream_ms: 2000});
  all[1].msg({type: "done"});
  assert.equal(await p, "done");
  assert.equal(s.unsentMs, 0);
});

test("stop with no connection reports the unsent audio and a second stop retries", async () => {
  const all = fakeSockets();
  const s = new SourceStream({base: "ws://x/ws", params: {session: "s"}, onMessage: () => {}});
  s.start();                                             // never opens
  s.pushAudio(ms(1500));
  assert.equal(await s.stop(50), "offline");
  assert.equal(s.unsentMs, 1500);
  const n = all.length;
  const p = s.stop(5000);                                // retry: a new connection from the held audio
  assert.equal(all.length, n + 1);
  all[n].open();
  assert.equal(audioMs(all[n]), 1500);
  all[n].msg({type: "commit", stream_ms: 1500});
  all[n].msg({type: "done"});
  assert.equal(await p, "done");
  assert.equal(s.unsentMs, 0);
});

test("done without a commit covering the audio leaves it counted as unsent", async () => {
  const all = fakeSockets();
  const s = new SourceStream({base: "ws://x/ws", params: {session: "s"}, onMessage: () => {}});
  s.start(); all[0].open();
  s.pushAudio(ms(1000));
  const p = s.stop(5000);
  all[0].msg({type: "commit", stream_ms: 600});
  all[0].msg({type: "done"});
  assert.equal(await p, "done");
  assert.equal(s.unsentMs, 400);
});

test("InputWatch: frames of silence are not a stall; no frames for stallMs is, and the resume reports the gap", () => {
  const w = new InputWatch({stallMs: 3000});
  w.frame(0);
  for (let t = 100; t <= 5000; t += 100) assert.equal(w.frame(t), null);   // quiet room: frames keep coming
  assert.equal(w.tick(5500), null);
  assert.deepEqual(w.tick(8000), {type: "stalled", since: 5000});
  assert.equal(w.tick(9000), null);                                       // reported once
  assert.deepEqual(w.frame(12000), {type: "resumed", from: 5000, to: 12000, gapMs: 7000});
  assert.equal(w.tick(12500), null);
});

test("notices go out at once and again on every later connection (a socket that died asleep loses them)", async () => {
  const all = fakeSockets();
  const s = new SourceStream({base: "ws://x/ws", params: {session: "s"}, onMessage: () => {}});
  s.start(); all[0].open();
  s.notice({type: "notice", kind: "input_stall", from_unix_ms: 1, to_unix_ms: 2});
  assert.deepEqual(texts(all[0]), ["live", "notice"]);
  all[0].drop();
  s.notice({type: "notice", kind: "input_stall", from_unix_ms: 3, to_unix_ms: 4});
  await new Promise((r) => setTimeout(r, 700));
  all[1].open();
  const sent = all[1].sent.filter((d) => typeof d === "string").map((d) => JSON.parse(d));
  assert.deepEqual(sent.filter((m) => m.type === "notice").map((m) => m.from_unix_ms), [1, 3]);
  assert.ok(sent.findIndex((m) => m.type === "notice") < sent.findIndex((m) => m.type === "live"));
  s.stopped = true; all[1].drop();
});

test("audio arriving after stop() is not sent or held (it would come after `end`)", async () => {
  const all = fakeSockets();
  const s = new SourceStream({base: "ws://x/ws", params: {session: "s"}, onMessage: () => {}});
  s.start(); all[0].open();
  s.pushAudio(ms(1000));
  const p = s.stop(5000);
  s.pushAudio(ms(100));                                  // a worklet frame already queued when stop was pressed
  assert.equal(audioMs(all[0]), 1000);
  all[0].msg({type: "commit", stream_ms: 1000});
  all[0].msg({type: "done"});
  assert.equal(await p, "done");
  assert.equal(s.unsentMs, 0);
  s.pushAudio(ms(100));
  assert.equal(s.buf.endMs, 1000);
});

test("InputWatch.open: a stall still going on when the meeting stops", () => {
  const w = new InputWatch({stallMs: 3000});
  w.frame(1000);
  assert.equal(w.open(2000), null);
  assert.deepEqual(w.open(20000), {type: "resumed", from: 1000, to: 20000, gapMs: 19000});
  const v = new InputWatch({stallMs: 3000});
  assert.equal(v.open(5000), null);                      // never had a frame: nothing to report
});

test("InputWatch reports a gap on the first frame even when no tick ran meanwhile (timers asleep too)", () => {
  const w = new InputWatch({stallMs: 3000});
  w.frame(1000);
  assert.deepEqual(w.frame(61000), {type: "resumed", from: 1000, to: 61000, gapMs: 60000});
  assert.equal(w.frame(61100), null);
  assert.equal(w.tick(62000), null);
});

// ---- CaptureClock: audio clock (worklet currentFrame) against arrival time. Measured in headless Chromium
// (scripts/capture_clock_probe.py): a 4 s main-thread block delivers every block late but none is lost (the offset
// baseline does not move); a 5 s suspended context moves the baseline by 5 s (audio really not captured).
import { CaptureClock } from "../../server/static/mvp/stream.js";

function feed(clock, msgs) {
  const out = [];
  for (const [t, f] of msgs) { const e = clock.push(t, f); if (e) out.push(e); }
  return out;
}
const SR48 = 48000, BLK = 128, BLK_MS = BLK / SR48 * 1000;
function steady(t0, f0, ms) {                    // blocks arriving on time
  const m = []; for (let x = 0; x <= ms; x += BLK_MS) m.push([t0 + x, f0 + Math.round(x / BLK_MS) * BLK]); return m;
}

test("CaptureClock: a busy main thread (late burst) is not a capture gap", () => {
  const c = new CaptureClock({sr: SR48});
  const a = steady(0, 0, 3000);
  const [tl, fl] = a[a.length - 1];
  const burst = [];                              // 4 s of blocks produced on time, all handled 4 s late within 40 ms
  for (let x = BLK_MS, i = 0; x <= 4000; x += BLK_MS, i++) burst.push([tl + 4000 + i * 0.025, fl + Math.round(x / BLK_MS) * BLK]);
  const [tb, fb] = burst[burst.length - 1];
  assert.deepEqual(feed(c, [...a, ...burst, ...steady(tb + BLK_MS, fb + BLK, 3000)]), []);
});

test("CaptureClock: a suspended context (no audio for 5 s) is a gap of that size, reported once", () => {
  const c = new CaptureClock({sr: SR48});
  const a = steady(0, 0, 3000);
  const [tl, fl] = a[a.length - 1];
  const ev = feed(c, [...a, ...steady(tl + 5000, fl + BLK, 3000)]);
  assert.equal(ev.length, 1);
  assert.ok(Math.abs(ev[0].gapMs - 5000) < 20, `gap ${ev[0].gapMs}`);
  assert.ok(Math.abs(ev[0].at - (tl + 5000)) < 20);
});

test("CaptureClock: jitter and a slow audio/wall clock drift are not gaps", () => {
  const c = new CaptureClock({sr: SR48});
  const m = [];
  for (let x = 0, i = 0; x <= 7200000; x += 20, i++)          // 2 h at one message per 20 ms, audio clock 0.03 % slow
    m.push([x + (i % 7) * 3, Math.round(x * 0.9997 * SR48 / 1000)]);
  assert.deepEqual(feed(c, m), []);
});

test("CaptureClock: the gap is placed at the audio received before it, and a slowly growing backlog is no gap", () => {
  const c = new CaptureClock({sr: SR48});
  const a = steady(0, 0, 3000);
  const [tl, fl] = a[a.length - 1];
  const [ev] = feed(c, [...a, ...steady(tl + 5000, fl + BLK, 3000)]);
  assert.ok(Math.abs(ev.posMs - a.length * BLK_MS) < 0.01, `posMs ${ev.posMs}`);
  const d = new CaptureClock({sr: SR48});
  const m = [];                                   // each block 0.3 ms later than the last for 6 s, then drained
  let lag = 0;
  for (let x = 0, i = 0; x <= 12000; x += BLK_MS, i++) {
    lag = x < 6000 ? lag + 0.3 * (BLK_MS / BLK_MS) : Math.max(0, lag - 1);
    m.push([x + lag, i * BLK]);
  }
  assert.ok(Math.max(...m.map(([t, f]) => t - f / SR48 * 1000)) > 600);   // the backlog itself exceeds minGapMs
  assert.deepEqual(feed(d, m), []);
});

test("CaptureClock: a second gap before the first is confirmed is reported on its own, in its place", () => {
  const c = new CaptureClock({sr: SR48});
  const a = steady(0, 0, 3000);
  const [t1, f1] = a[a.length - 1];
  const b = steady(t1 + 5000, f1 + BLK, 500);                 // 5 s lost, 0.5 s of audio
  const [t2, f2] = b[b.length - 1];
  const d = steady(t2 + 60000, f2 + BLK, 3000);               // then 60 s lost
  const ev = feed(c, [...a, ...b, ...d]);
  assert.equal(ev.length, 2);
  assert.ok(Math.abs(ev[0].gapMs - 5000) < 20 && Math.abs(ev[1].gapMs - 60000) < 20, JSON.stringify(ev));
  assert.ok(Math.abs(ev[1].posMs - (a.length + b.length) * BLK_MS) < 0.01);
});

test("CaptureClock: an hour asleep is measured to the millisecond (no baseline creep across the gap)", () => {
  const c = new CaptureClock({sr: SR48});
  const a = steady(0, 0, 3000);
  const [tl, fl] = a[a.length - 1];
  const [ev] = feed(c, [...a, ...steady(tl + 3600000, fl + BLK, 3000)]);
  assert.ok(Math.abs(ev.gapMs - 3600000) < 5, `gap ${ev.gapMs}`);
});

test("CaptureClock: flush() reports a gap still waiting for confirmation (the meeting stopped right after it)", () => {
  const c = new CaptureClock({sr: SR48});
  const a = steady(0, 0, 3000);
  const [tl, fl] = a[a.length - 1];
  assert.deepEqual(feed(c, [...a, ...steady(tl + 5000, fl + BLK, 50)]), []);
  const ev = c.flush();
  assert.ok(ev && Math.abs(ev.gapMs - 5000) < 20);
  assert.equal(c.flush(), null);
});
