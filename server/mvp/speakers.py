"""Who spoke when, from the diarization worker's frame probabilities (Nemotron 3 Diarization: 80 ms frames, 8 speakers).

A frame's speaker is the most probable speaker with probability >= threshold, else None (silence / unsure). Every
speaker's probability is kept as well (probs_at, mean_probs): two people talking at once is only visible there.
Times are positions in the source's audio stream (ms), the same clock as the gateway's start_ms/end_ms."""
from collections import Counter


class SpeakerTimeline:
    def __init__(self, frame_ms: int = 80, threshold: float = 0.5):
        self.frame_ms, self.threshold = frame_ms, threshold
        self.frames = {}          # frame index -> speaker index or None
        self.probs = {}           # frame index -> every speaker's probability (list)
        self.covered_ms = 0

    def add(self, from_ms: int, probs: list) -> None:
        i0 = int(round(from_ms / self.frame_ms))
        for k, p in enumerate(probs):
            best = max(range(len(p)), key=lambda j: p[j]) if p else None
            self.frames[i0 + k] = best if best is not None and p[best] >= self.threshold else None
            self.probs[i0 + k] = [float(x) for x in p]
        self.covered_ms = max(self.covered_ms, int(from_ms) + len(probs) * self.frame_ms)

    def speaker_at(self, ms: int):
        return self.frames.get(int(ms // self.frame_ms))

    def probs_at(self, ms: int):
        return self.probs.get(int(ms // self.frame_ms))

    def mean_probs(self, start_ms: int, end_ms: int):
        """Each speaker's mean probability over the frames of [start_ms, end_ms) the timeline has; None if it has none.
        Rows can differ in width (after a diarizer reconnect the new speakers sit after the old ones): missing = 0."""
        rows = [self.probs[i] for i, _ in self._range(start_ms, end_ms) if i in self.probs]
        if not rows:
            return None
        w = max(len(r) for r in rows)
        return [sum(r[k] for r in rows if k < len(r)) / len(rows) for k in range(w)]

    def _range(self, start_ms: int, end_ms: int):
        for i in range(int(start_ms // self.frame_ms), int(-(-end_ms // self.frame_ms))):
            yield i, self.frames.get(i)

    def label(self, start_ms: int, end_ms: int):
        c = Counter(s for _, s in self._range(start_ms, end_ms) if s is not None)
        return f"S{c.most_common(1)[0][0] + 1}" if c else None

    def change_points(self, start_ms: int, end_ms: int, min_run_ms: int = 400) -> list:
        """Stream ms where another speaker takes over and then speaks >= min_run_ms (None frames are skipped, a
        shorter interjection is ignored). The first sufficiently long run sets the current speaker, no boundary."""
        runs = []                 # [speaker, first frame index, voiced frame count]
        for i, s in self._range(start_ms, end_ms):
            if s is None:
                continue
            if runs and runs[-1][0] == s:
                runs[-1][2] += 1
            else:
                runs.append([s, i, 1])
        need = max(1, int(-(-min_run_ms // self.frame_ms)))
        cur, out = None, []
        for s, i, n in runs:
            if n < need or s == cur:
                continue
            if cur is not None:
                out.append(i * self.frame_ms)
            cur = s
        return out
