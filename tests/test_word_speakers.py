from server.mvp.speakers import SpeakerTimeline
from server.mvp.word_speakers import word_parts, words_match


def tl_from(runs, start_ms=0, n=4):
    """runs = [(probability row or speaker index or None, ms), ...] -> timeline of 80 ms frames."""
    t = SpeakerTimeline()
    frames = []
    for spk, ms in runs:
        if isinstance(spk, list):
            row = spk
        else:
            row = [0.0] * n
            if spk is not None:
                row[spk] = 0.9
        frames += [row] * (ms // 80)
    t.add(start_ms, frames)
    return t


def joined(parts):
    return " ".join(p["text"] for p in parts)


def test_two_speakers_cut_between_their_words():
    t = tl_from([(0, 1600), (1, 1600)], start_ms=1000)
    words = [["가나", 0, 500], ["다라", 500, 1500], ["마바", 1700, 2400], ["사아", 2400, 3100]]
    parts = word_parts(words, 1000, 4200, t)
    assert parts == [{"text": "가나 다라", "speaker": "S1", "start_ms": 1000, "end_ms": 2600},
                     {"text": "마바 사아", "speaker": "S2", "start_ms": 2600, "end_ms": 4200}]


def test_short_interjection_stays_in_the_part():
    t = tl_from([(0, 1040), (1, 240), (0, 1200)])
    words = [["가", 0, 960], ["네", 1040, 1280], ["다", 1300, 2400]]
    parts = word_parts(words, 0, 2480, t)
    assert len(parts) == 1 and parts[0]["speaker"] == "S1" and parts[0]["text"] == "가 네 다"


def test_three_speakers():
    t = tl_from([(0, 1040), (1, 1040), (2, 1040)])
    words = [["가", 0, 960], ["나", 1040, 2000], ["다", 2080, 3040]]
    parts = word_parts(words, 0, 3120, t)
    assert [p["speaker"] for p in parts] == ["S1", "S2", "S3"]
    assert [p["text"] for p in parts] == ["가", "나", "다"]


def test_speaker_comes_from_probabilities_not_top_labels():
    """Two frames where speaker 1 barely leads and one where speaker 2 is sure: by top label speaker 1 has the
    majority, by probability speaker 2 talks."""
    t = tl_from([([0.51, 0.49, 0, 0], 160), ([0.0, 0.99, 0, 0], 80)])
    parts = word_parts([["네", 0, 240]], 0, 240, t)
    assert parts[0]["speaker"] == "S2"


def test_unsure_word_keeps_the_current_speaker():
    t = tl_from([(0, 1040), ([0.2, 0.3, 0, 0], 480), (0, 1040)])
    words = [["가", 0, 1000], ["음", 1040, 1500], ["다", 1520, 2560]]
    parts = word_parts(words, 0, 2560, t)
    assert len(parts) == 1 and parts[0]["speaker"] == "S1"


def test_untimed_words_follow_their_neighbour():
    t = tl_from([(0, 1600), (1, 1600)])
    words = [["-", None, None], ["가나", 0, 1500], ["?", None, None], ["마바", 1700, 3100]]
    parts = word_parts(words, 0, 3200, t)
    assert [p["text"] for p in parts] == ["- 가나 ?", "마바"]


def test_text_is_kept_word_for_word():
    t = tl_from([(0, 800), (1, 800), (0, 800), (1, 800)])
    words = [[w, 200 * i, 200 * i + 180] for i, w in enumerate("가 나 다 라 마 바 사 아 자 차 카 타 파 하 거 너".split())]
    parts = word_parts(words, 0, 3200, t)
    assert joined(parts) == " ".join(w[0] for w in words)
    assert len(parts) == 4


def test_no_diarization_gives_one_unlabelled_part():
    t = SpeakerTimeline()
    parts = word_parts([["가", 0, 400], ["나", 400, 800]], 0, 800, t)
    assert parts == [{"text": "가 나", "speaker": None, "start_ms": 0, "end_ms": 800}]


def test_no_timed_word_gives_one_part():
    t = tl_from([(0, 800)])
    parts = word_parts([["가", None, None]], 0, 800, t)
    assert parts == [{"text": "가", "speaker": None, "start_ms": 0, "end_ms": 800}]


def test_words_match_the_final_text():
    w = [["가나", 0, 100], ["다라.", 100, 200]]
    assert words_match(w, "가나 다라.")
    assert words_match(w, " 가나  다라. ")
    assert not words_match(w, "가나")                 # the guard cut the text
    assert not words_match(None, "가나 다라.")
    assert not words_match([], "가나")
    assert not words_match([["가나"]], "가나")          # malformed


def test_short_runs_never_add_up_to_a_split():
    """A short run of another speaker joins the current part even when the next short run would make it look long: the
    same parts as SpeakerTimeline.change_points (one boundary, where S3 starts)."""
    t = tl_from([(0, 1040), (1, 320), (0, 400), (2, 1200)])
    words = [["a1", 0, 480], ["a2", 480, 1000], ["b1", 1010, 1350], ["a3", 1400, 1700], ["c1", 1800, 2300],
             ["c2", 2300, 2900]]
    parts = word_parts(words, 0, 2960, t)
    assert [(p["text"], p["speaker"]) for p in parts] == [("a1 a2 b1 a3", "S1"), ("c1 c2", "S3")]
    assert t.change_points(0, 2960) == [1760]


def test_words_without_any_time_do_not_match():
    assert not words_match([["가", None, None], ["나", None, None]], "가 나")


def test_malformed_words_do_not_raise():
    assert not words_match([{"a": 1}], "a")
    assert not words_match([["a", 0]], "a")
    assert not words_match("a", "a")
