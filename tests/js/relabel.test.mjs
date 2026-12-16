import test from "node:test";
import assert from "node:assert/strict";
import {progress, choices} from "../../server/static/mvp/relabel.js";
const u = (speaker, by, ms = 1500, source = "mic") => ({source, speaker, speaker_by: by, start_ms: 0, end_ms: ms});

test("ready needs two speakers with two long-enough lines each", () => {
  assert.equal(progress([]).ready, false);
  assert.equal(progress([u("S1", "user"), u("S1", "user")]).ready, false);
  const three = [u("S1", "user"), u("S1", "user"), u("S3", "user")];
  assert.equal(progress(three).ready, false);
  assert.equal(progress([...three, u("S3", "user", 900)]).ready, false);      // too short to count
  const p = progress([...three, u("S3", "user")]);
  assert.equal(p.ready, true); assert.deepEqual(p.n, {S1: 2, S3: 2});
});
test("speakers without an example are named, the remote side is ignored", () => {
  const p = progress([u("S1", "user"), u("S2"), u("S10", "auto"), u(undefined), u("S7", undefined, 1500, "sys")]);
  assert.deepEqual(p.lost, ["S2", "S10"]); assert.equal(p.auto, true);
});
test("choices: speakers in use plus one new person", () => {
  assert.deepEqual(choices([]), ["S1", "S2"]);
  assert.deepEqual(choices([u("S1"), u("S2")]), ["S1", "S2", "S3"]);
  assert.deepEqual(choices([u("S1"), u("S9")]), ["S1", "S2", "S9", "S10"]);
});
