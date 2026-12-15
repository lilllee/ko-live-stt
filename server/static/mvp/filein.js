// Feed a decoded audio file into a SourceStream faster than real time, with flow control (2026-12-14).
// The stream's ResendBuffer holds audio until the server commits it; pushing a whole file at once would overflow
// that buffer and be reported as lost audio. So frames go in only while the uncommitted audio is under `aheadMs`.
//   feedFile(stream, pcm, {aheadMs, frame, sleep, ctl, onProgress}) -> true when all audio was pushed, false if aborted
export const SR = 16000, FRAME = 1600;

export async function feedFile(stream, pcm, {aheadMs = 30000, frame = FRAME, sleep = (ms) => new Promise((r) => setTimeout(r, ms)),
                                            ctl = {aborted: false}, onProgress = () => {}} = {}) {
  const totalMs = Math.round(pcm.length * 1000 / SR);
  for (let i = 0; i < pcm.length; i += frame) {
    while (!ctl.aborted && stream.buf.endMs - stream.buf.startMs > aheadMs) await sleep(50);
    if (ctl.aborted) return false;
    stream.pushAudio(pcm.subarray(i, Math.min(i + frame, pcm.length)));
    onProgress(Math.round(Math.min(i + frame, pcm.length) * 1000 / SR), totalMs);
    if (ctl.aborted) return false;
  }
  return true;
}
