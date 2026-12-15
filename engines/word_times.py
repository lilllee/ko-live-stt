"""Word timestamps of a final, in the form the gateway uses to split it by speaker (server/mvp/word_speakers.py).

No torch here: the gateway's tests import it."""
import unicodedata


def _nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def token_times(text: str, chunks: list):
    """Aligned words ([{"text", "timestamp": (start_s, end_s)}], in order, words without a time left out, as Cohere
    Transcribe 2's processor.align_word_timestamps returns them) -> one [token, start_ms, end_ms] per whitespace token
    of `text`, times None for a token it did not time. None when the aligned words are not tokens of `text` in order.
    The aligner returns NFKC forms ("…" -> "...", "？" -> "?"), so tokens are compared in that form; the output keeps
    the text's own tokens."""
    toks = text.split()
    if not toks:
        return None
    out = [[t, None, None] for t in toks]
    j = 0
    for c in chunks:
        w = _nfkc(str(c.get("text", "")).strip())
        while j < len(toks) and _nfkc(toks[j]) != w:
            j += 1
        if j == len(toks):
            return None
        s, e = c["timestamp"]
        out[j][1], out[j][2] = round(1000 * s), round(1000 * e)
        j += 1
    return out
