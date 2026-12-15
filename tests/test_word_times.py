from engines.word_times import token_times


def test_every_token_timed():
    chunks = [{"text": "안녕하세요.", "timestamp": (0.08, 0.64)}, {"text": "네", "timestamp": (0.72, 0.9)}]
    assert token_times("안녕하세요. 네", chunks) == [["안녕하세요.", 80, 640], ["네", 720, 900]]


def test_tokens_without_time_get_none():
    """Punctuation-only words have no CTC label, so Cohere leaves them out of its timed words."""
    chunks = [{"text": "가나", "timestamp": (0.0, 0.4)}, {"text": "다라", "timestamp": (0.5, 0.9)}]
    assert token_times("가나 - 다라 ?", chunks) == [["가나", 0, 400], ["-", None, None], ["다라", 500, 900],
                                                   ["?", None, None]]


def test_words_not_in_the_text_mean_no_times():
    """The text was changed after alignment (repeats collapsed): the timed words cannot be trusted."""
    chunks = [{"text": "가", "timestamp": (0.0, 0.2)}, {"text": "나", "timestamp": (0.2, 0.4)},
              {"text": "가", "timestamp": (0.4, 0.6)}, {"text": "나", "timestamp": (0.6, 0.8)}]
    assert token_times("가 나", chunks) is None


def test_empty_text():
    assert token_times("", []) is None


def test_aligner_normalises_unicode():
    """The aligner returns NFKC forms ("…" -> "...", fullwidth "？" -> "?"); the final's own tokens are kept."""
    chunks = [{"text": "그래서...", "timestamp": (0.0, 0.5)}, {"text": "네?", "timestamp": (0.6, 0.8)}]
    assert token_times("그래서… 네？", chunks) == [["그래서…", 0, 500], ["네？", 600, 800]]
