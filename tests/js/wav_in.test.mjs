import test from "node:test";
import assert from "node:assert/strict";
import { mixdown } from "../../server/static/wav_in.js";

test("mixdown averages channels into mono Int16", () => {
  const l = Float32Array.from([0.5, -0.5, 0.0]), r = Float32Array.from([0.5, 0.5, 0.0]);
  const out = mixdown([l, r]);
  assert.ok(out instanceof Int16Array);
  assert.deepEqual([...out], [16384, 0, 0]);
});

test("mixdown clips out-of-range samples", () => {
  const out = mixdown([Float32Array.from([1.5, -1.5])]);
  assert.deepEqual([...out], [32767, -32768]);
});

test("mixdown caps the length at maxSamples", () => {
  const out = mixdown([new Float32Array(10)], 4);
  assert.equal(out.length, 4);
});

test("mixdown of no channels is empty", () => {
  assert.equal(mixdown([]).length, 0);
});
