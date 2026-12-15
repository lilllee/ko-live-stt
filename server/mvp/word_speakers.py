"""Split a final at speaker changes from its own word timestamps (no re-transcription).

The ASR worker times every word of a final (Cohere Transcribe 2: word timestamps from the same encoder pass). Each
word gets the speaker with the highest mean diarization probability over the word's frames (all speakers'
probabilities, so a speaker who barely leads on top labels does not win a word another speaker clearly says); a word
nobody is sure about (< min_prob) keeps the current speaker. Consecutive words of one speaker form a run. Going left to
right, a run takes over only if it lasts >= min_run_ms by itself; a shorter one (an interjection) joins the current part,
and the runs before the first long one join it (the rule of SpeakerTimeline.change_points). Each part is cut halfway
between its last word and the first word of the next. The parts carry
the final's own words, so splitting never changes the text."""

Word = list   # [token, start_ms or None, end_ms or None], times relative to the utterance start


def words_match(words, text: str) -> bool:
    """True when `words` is one [token, start, end] per whitespace token of `text`, in order, with at least one word
    timed."""
    if not isinstance(words, list) or not words:
        return False
    if not all(isinstance(w, (list, tuple)) and len(w) == 3 for w in words):
        return False
    return [w[0] for w in words] == text.split() and any(w[1] is not None and w[2] is not None for w in words)


def _word_speaker(timeline, a: int, b: int, min_prob: float):
    m = timeline.mean_probs(a, max(b, a + 1))
    if not m:
        return None
    k = max(range(len(m)), key=lambda j: m[j])
    return k if m[k] >= min_prob else None


def word_parts(words, start_ms: int, end_ms: int, timeline, min_run_ms: int = 400, min_prob: float = 0.5) -> list:
    """[{"text", "speaker" ("S1".. or None), "start_ms", "end_ms"}] covering [start_ms, end_ms] in stream ms."""
    if not words:
        return [{"text": "", "speaker": None, "start_ms": start_ms, "end_ms": end_ms}]
    timed = [w[1] is not None and w[2] is not None for w in words]
    spk = [_word_speaker(timeline, start_ms + w[1], start_ms + w[2], min_prob) if t else None
           for w, t in zip(words, timed)]
    # an unsure or untimed word keeps the speaker before it (the first ones take the first known speaker)
    first = next((s for s in spk if s is not None), None)
    cur = first
    for i, s in enumerate(spk):
        if s is None:
            spk[i] = cur
        else:
            cur = s
    # [speaker, first word index, last word index, start ms, end ms] (times of its timed words). Every run but a lone
    # one holds a timed word: an untimed word only ever continues the run before it (or the first run).
    runs = []
    for i, (w, s) in enumerate(zip(words, spk)):
        if runs and runs[-1][0] == s:
            r = runs[-1]
            r[2] = i
            if timed[i]:
                r[3] = w[1] if r[3] is None else r[3]
                r[4] = w[2]
        else:
            runs.append([s, i, i, w[1] if timed[i] else None, w[2] if timed[i] else None])

    # left to right: a run starts a new part only if it is long enough by itself and another speaker's; the runs
    # before the first long one join it
    parts = []          # [speaker, first word, last word, start ms, end ms] like runs
    for r in runs:
        ok = r[3] is not None and r[4] - r[3] >= min_run_ms
        if not parts:
            if ok:
                parts.append([r[0], 0, r[2], r[3], r[4]])
            continue
        p = parts[-1]
        if ok and r[0] != p[0]:
            parts.append(list(r))
        else:
            p[2] = r[2]
            if r[4] is not None:
                p[4] = r[4]
    if not parts:       # nobody talks long enough: one part with the speaker of the longest run
        best = max(runs, key=lambda r: (r[4] - r[3]) if r[3] is not None else -1)
        return [{"text": " ".join(w[0] for w in words), "speaker": f"S{best[0] + 1}" if best[0] is not None else None,
                 "start_ms": start_ms, "end_ms": end_ms}]
    runs = parts
    cuts = [start_ms]
    for r, q in zip(runs, runs[1:]):
        c = start_ms + (r[4] + q[3]) // 2
        cuts.append(min(max(c, cuts[-1]), end_ms))
    cuts.append(end_ms)
    return [{"text": " ".join(w[0] for w in words[r[1]:r[2] + 1]),
             "speaker": f"S{r[0] + 1}" if r[0] is not None else None,
             "start_ms": a, "end_ms": b} for r, a, b in zip(runs, cuts, cuts[1:])]
