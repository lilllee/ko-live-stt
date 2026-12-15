// Audio-file input for the bench page (2026-12-14): decode a WAV/MP3/M4A… file in the browser to 16 kHz mono
// Int16 PCM, the same shape the microphone path produces, so the file can be re-sent to any model exactly like a
// recording. Decoding happens in the browser; for local models nothing leaves the machine. For the "[외부 전송]"
// cloud test models the file audio goes to the provider, same as the microphone would.

export const SR = 16000;

// Average the channels into one, scale to Int16 with clipping, keep at most maxSamples samples.
export function mixdown(channels, maxSamples = Infinity) {
  if (!channels.length) return new Int16Array(0);
  const n = Math.min(channels[0].length, maxSamples), out = new Int16Array(n), k = channels.length;
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (const c of channels) s += c[i];
    out[i] = Math.max(-32768, Math.min(32767, Math.round(s / k * 32767)));
  }
  return out;
}

// Browser only: decode a File/Blob and resample to SR via an OfflineAudioContext (Chrome/Edge/Firefox resample
// inside decodeAudioData when the context runs at a different rate). Returns {pcm, duration_s, input_rate, channels}.
export async function decodeFile(file, maxSeconds = 3600) {
  const buf = await file.arrayBuffer();
  const ctx = new OfflineAudioContext(1, 1, SR);
  const ab = await ctx.decodeAudioData(buf);
  const chans = [];
  for (let c = 0; c < ab.numberOfChannels; c++) chans.push(ab.getChannelData(c));
  let pcm = mixdown(chans, Math.round(maxSeconds * SR));
  if (ab.sampleRate !== SR) pcm = mixdown([resample(ab, SR)], Math.round(maxSeconds * SR));
  return {pcm, duration_s: pcm.length / SR, input_rate: ab.sampleRate, channels: ab.numberOfChannels};
}

// Fallback when decodeAudioData kept the file's own rate (Safari): linear interpolation of the mono mix.
function resample(ab, sr) {
  const chans = [];
  for (let c = 0; c < ab.numberOfChannels; c++) chans.push(ab.getChannelData(c));
  const mono = new Float32Array(ab.length);
  for (let i = 0; i < ab.length; i++) { let s = 0; for (const c of chans) s += c[i]; mono[i] = s / chans.length; }
  const ratio = ab.sampleRate / sr, n = Math.floor(ab.length / ratio), out = new Float32Array(n);
  for (let i = 0; i < n; i++) { const p = i * ratio, j = Math.floor(p), f = p - j; out[i] = mono[j] * (1 - f) + (mono[Math.min(j + 1, ab.length - 1)] || 0) * f; }
  return out;
}
