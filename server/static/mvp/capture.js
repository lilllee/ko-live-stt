// Audio capture for the MVP page: MediaStream -> AudioWorklet -> 16 kHz Int16 chunks of 100 ms.
// Resampler / micConstraints / makeCtx are copies of the bench page (server/static/index.html), which is left
// untouched on purpose (2026-12-11 decision: the bench UI is frozen).

export const SR = 16000;
export const FRAME = 1600;            // 100 ms
export const IS_SAFARI = typeof navigator !== "undefined" &&
  /safari/i.test(navigator.userAgent) && !/chrome|chromium|crios|edg|android/i.test(navigator.userAgent);

// Default browser processing on: echo cancellation + noise suppression + AGC (AGC off made phone input -43..-55 dBFS).
export function micConstraints() {
  return {channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true};
}

export function makeCtx() {
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!IS_SAFARI) { try { const c = new AC({sampleRate: SR}); if (c.sampleRate === SR) return c; c.close(); } catch (e) {} }
  return new AC();
}

// Windowed-sinc (Blackman) low-pass at 7.2 kHz on the input rate, then fractional decimation (linear interpolation).
export class Resampler {
  constructor(inRate) {
    this.ratio = inRate / SR;
    if (this.ratio === 1) return;
    const fc = 7200 / inRate, N = 2 * Math.round(10 * this.ratio) + 1, M = (N - 1) / 2;
    const h = new Float32Array(N); let sum = 0;
    for (let n = 0; n < N; n++) {
      const t = n - M, sinc = t === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * t) / (Math.PI * t);
      const w = 0.42 - 0.5 * Math.cos(2 * Math.PI * n / (N - 1)) + 0.08 * Math.cos(4 * Math.PI * n / (N - 1));
      h[n] = sinc * w; sum += h[n];
    }
    for (let n = 0; n < N; n++) h[n] /= sum;
    this.h = h; this.hist = new Float32Array(N - 1); this.y = new Float32Array(0); this.pos = 0;
  }
  push(x) {
    if (this.ratio === 1) return x;
    const h = this.h, N = h.length, b = new Float32Array(this.hist.length + x.length);
    b.set(this.hist); b.set(x, this.hist.length);
    const f = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) { let s = 0; const e = i + N - 1; for (let k = 0; k < N; k++) s += h[k] * b[e - k]; f[i] = s; }
    this.hist = b.subarray(b.length - (N - 1)).slice();
    const y = new Float32Array(this.y.length + f.length); y.set(this.y); y.set(f, this.y.length);
    const out = [], r = this.ratio;
    while (this.pos + 1 < y.length) {
      const a = Math.floor(this.pos), fr = this.pos - a;
      out.push(y[a] * (1 - fr) + y[a + 1] * fr); this.pos += r;
    }
    const keep = Math.min(Math.floor(this.pos), y.length); this.y = y.subarray(keep).slice(); this.pos -= keep;
    return Float32Array.from(out);
  }
}

export function toInt16(f) {
  const o = new Int16Array(f.length);
  for (let i = 0; i < f.length; i++) o[i] = Math.max(-32768, Math.min(32767, Math.round(f[i] * 32767)));
  return o;
}

const workletReady = new WeakMap();        // one addModule per AudioContext
function ensureWorklet(ctx) {
  if (!workletReady.has(ctx)) {
    // every block carries its frame on the audio clock and the wall clock read on the audio thread, which a busy
    // page does not delay (see CaptureClock in stream.js)
    const code = `class Cap extends AudioWorkletProcessor{process(i){const c=i[0][0];if(c)this.port.postMessage({f:currentFrame,t:typeof Date==="function"?Date.now():0,x:c.slice(0)});return true}}registerProcessor("cap",Cap)`;
    workletReady.set(ctx, ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([code], {type: "application/javascript"}))));
  }
  return workletReady.get(ctx);
}

// Starts capturing `stream` into onPcm(Int16Array of FRAME samples); onLevel(rms 0..1) and onBlock(arrival unix ms,
// audio-clock frame, samples) per worklet block. Returns a stop() function.
export async function capture(ctx, stream, onPcm, onLevel, onBlock) {
  await ensureWorklet(ctx);
  const node = new AudioWorkletNode(ctx, "cap");
  const src = ctx.createMediaStreamSource(stream);
  src.connect(node);
  const rs = new Resampler(ctx.sampleRate);
  let acc = new Int16Array(0);
  node.port.onmessage = (ev) => {
    const x = ev.data.x;
    // Date.now (not performance.now): it keeps counting while the laptop sleeps
    if (onBlock) onBlock(ev.data.t || Date.now(), ev.data.f, x.length);
    if (onLevel) { let s2 = 0; for (let i = 0; i < x.length; i++) s2 += x[i] * x[i]; onLevel(Math.sqrt(s2 / x.length)); }
    const p = toInt16(rs.push(x)); if (!p.length) return;
    const b = new Int16Array(acc.length + p.length); b.set(acc); b.set(p, acc.length); acc = b;
    while (acc.length >= FRAME) { onPcm(acc.slice(0, FRAME)); acc = acc.slice(FRAME); }
  };
  return () => { node.port.onmessage = null; try { src.disconnect(); node.disconnect(); } catch (e) {} };
}

