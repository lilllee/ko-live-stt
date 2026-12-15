"""Cut an utterance's final text into speaker parts without re-transcribing it.

Transcribing each speaker's part on its own loses the context of the whole utterance and cuts words in half: on the
three 10-minute YouTube clips that raised the character error rate from 16.6/21.9/13.6 % to 20.9/26.7/16.7 %. So the
parts are still transcribed, but only as guides that show where in the whole-utterance text each part ends; the text
itself is the final's, word for word. Cuts fall on spaces (Korean word units), never inside a word.
When the guides do not resemble the text, the cut follows the parts' durations instead. When they do but leave fewer
than two non-empty pieces (the final dropped a short reply that the part's own transcription kept), that is the answer:
no words for the reply, and the gateway keeps one majority label."""

MAX_GUIDE_ERROR = 0.5     # guides farther than this (edit distance / length) from the text say nothing about it


def _chars(words: list) -> tuple:
    """Letters/digits of the words (spaces and punctuation are not compared) and each word's start in that string."""
    s, starts = [], []
    for w in words:
        starts.append(len(s))
        s.extend(c for c in w if c.isalnum())
    return s, starts + [len(s)]


def _aligned_cuts(words: list, guides: list):
    a, edges = _chars(words)
    b, bounds = [], []
    for g in guides:
        b.extend(c for c in g if c.isalnum())
        bounds.append(len(b))
    if not a or not b:
        return None
    n, m = len(a), len(b)
    if abs(n - m) > MAX_GUIDE_ERROR * max(n, m):      # the edit distance is at least |n - m|: skip the table
        return None
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ai, row, up = a[i - 1], d[i], d[i - 1]
        for j in range(1, m + 1):
            row[j] = min(up[j] + 1, row[j - 1] + 1, up[j - 1] + (ai != b[j - 1]))
    if d[n][m] > MAX_GUIDE_ERROR * max(n, m):
        return None
    # walk back along one cheapest path; column j of the guides lines up with text positions lo[j]..hi[j]
    lo, hi = [n] * (m + 1), [0] * (m + 1)
    i, j = n, m
    while True:
        lo[j], hi[j] = min(lo[j], i), max(hi[j], i)
        if i == 0 and j == 0:
            break
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return [_nearest_edge(edges, (lo[j] + hi[j]) / 2) for j in bounds[:-1]]


def _time_cuts(words: list, spans: list) -> list:
    _, edges = _chars(words)
    total = sum(b - a for a, b in spans) or 1
    cuts, done = [], 0
    for a, b in spans[:-1]:
        done += b - a
        cuts.append(_nearest_edge(edges, edges[-1] * done / total))
    return cuts


def _nearest_edge(edges: list, pos: float) -> int:
    """Word index whose start is closest to a character position (len(words) = after the last word)."""
    return min(range(len(edges)), key=lambda k: abs(edges[k] - pos))


def _pieces(words: list, cuts: list) -> list:
    bounds = [0]
    for c in cuts:
        bounds.append(min(max(c, bounds[-1]), len(words)))
    bounds.append(len(words))
    return [" ".join(words[x:y]) for x, y in zip(bounds, bounds[1:])]


def split_text(text: str, guides: list, spans: list) -> list:
    """`text` cut into len(guides) pieces (some may be empty) in the order of `guides`, the separately transcribed
    parts, whose stream times are `spans` [(start_ms, end_ms)]. The pieces joined with spaces are `text`'s words."""
    words = text.split()
    if len(guides) < 2:
        return [" ".join(words)][:len(guides)]
    cuts = _aligned_cuts(words, guides)
    return _pieces(words, cuts if cuts is not None else _time_cuts(words, spans))
