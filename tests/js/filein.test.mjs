import test from "node:test";
import assert from "node:assert/strict";
import { feedFile } from "../../server/static/mvp/filein.js";

// a stand-in for SourceStream: holds audio until commit(), like ResendBuffer
function fakeStream() {
  const s = {pushed: [], start: 0, end: 0};
  s.buf = {get startMs() { return s.start; }, get endMs() { return s.end; }};
  s.pushAudio = (pcm) => { s.pushed.push(pcm.length); s.end += pcm.length / 16; };
  s.commit = (ms) => { s.start = ms; };
  return s;
}

test("feedFile pushes the whole file in 100 ms frames", async () => {
  const s = fakeStream(), waits = [];
  await feedFile(s, new Int16Array(16000 * 2 + 800), {aheadMs: 60000, sleep: async () => waits.push(1)});
  assert.equal(s.pushed.length, 21);
  assert.equal(s.pushed.reduce((a, b) => a + b, 0), 16000 * 2 + 800);
  assert.equal(waits.length, 0);
});

test("feedFile waits while more than aheadMs is uncommitted", async () => {
  const s = fakeStream(); let waited = 0;
  const done = await feedFile(s, new Int16Array(16000 * 3), {aheadMs: 1000, sleep: async () => { waited++; s.commit(s.end - 500); }});
  assert.ok(waited > 0);
  assert.equal(done, true);
  assert.equal(s.pushed.length, 30);
});

test("feedFile stops early when aborted and reports progress", async () => {
  const s = fakeStream(), prog = []; const ctl = {aborted: false};
  const r = await feedFile(s, new Int16Array(16000), {aheadMs: 60000, sleep: async () => {}, ctl,
    onProgress: (ms, total) => { prog.push(ms); if (ms >= 300) ctl.aborted = true; }});
  assert.equal(r, false);
  assert.equal(s.pushed.length, 3);
  assert.deepEqual(prog, [100, 200, 300]);
});
