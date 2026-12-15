from server.mvp.split_text import split_text


def same_chars(pieces, text):
    return "".join(pieces).replace(" ", "") == text.replace(" ", "")


def test_cuts_where_the_guides_change():
    text = "오늘 회의 시작합니다 네 좋습니다"
    assert split_text(text, ["오늘 회의 시작합니다", "네 좋습니다"], [(0, 3000), (3000, 4500)]) == \
        ["오늘 회의 시작합니다", "네 좋습니다"]


def test_guide_mistakes_never_reach_the_text():
    text = "그래서 저희가 이번에 출시한 제품은 네 맞아요"
    pieces = split_text(text, ["그래서 저이가 이번에 출시한 재품은", "네 마자요"], [(0, 4000), (4000, 5000)])
    assert pieces == ["그래서 저희가 이번에 출시한 제품은", "네 맞아요"]


def test_cut_inside_a_word_moves_to_the_nearest_word_edge():
    text = "오늘 회의 시작합니다 네 좋습니다"
    assert split_text(text, ["오늘 회의 시작합니", "다 네 좋습니다"], [(0, 3000), (3000, 4500)]) == \
        ["오늘 회의 시작합니다", "네 좋습니다"]


def test_three_speakers():
    text = "그 일정은 다음 주로 미루죠 저는 괜찮아요 저도요"
    pieces = split_text(text, ["그 일정은 다음 주로 미루죠", "저는 괜찬아요", "저도요"],
                        [(0, 3000), (3000, 4200), (4200, 5000)])
    assert pieces == ["그 일정은 다음 주로 미루죠", "저는 괜찮아요", "저도요"]


def test_guides_unlike_the_text_cut_by_time():
    text = "가나 다라 마바 사아"
    assert split_text(text, ["part 1000ms", "part 1000ms"], [(0, 1000), (1000, 2000)]) == ["가나 다라", "마바 사아"]
    assert split_text(text, ["part 3000ms", "part 1000ms"], [(0, 3000), (3000, 4000)]) == ["가나 다라 마바", "사아"]


def test_one_word_cannot_be_split():
    pieces = split_text("네", ["네", "네"], [(0, 500), (500, 1000)])
    assert len(pieces) == 2 and sum(1 for p in pieces if p) == 1 and same_chars(pieces, "네")


def test_text_is_kept_character_for_character():
    text = "아 그러니까 그게 제가 말씀드린 거는요, 예산이 3억 정도? 네 네 맞습니다."
    for guides, spans in [
        (["아 그러니까 그게 제가 말씀드린 거는요", "예산이 삼억 정도 네 네 맞습니다"], [(0, 3000), (3000, 6000)]),
        (["그러니까", "말씀드린", "맞습니다"], [(0, 1000), (1000, 3000), (3000, 6000)]),
        (["완전히 다른 말", "엉뚱한 소리"], [(0, 100), (100, 6000)]),
    ]:
        pieces = split_text(text, guides, spans)
        assert len(pieces) == len(guides) and same_chars(pieces, text)


def test_backchannel_missing_from_the_final_takes_no_words():
    """The whole-utterance final often drops a short reply the part's own transcription kept: the alignment then shows
    that the reply has no words in the text, so nobody's words go to that speaker (the gateway keeps one label)."""
    text = "그러니까 제가 말씀드린 건 예산이 부족하다는 거예요"
    assert split_text(text, ["네", text], [(0, 600), (600, 6000)]) == ["", text]
    assert split_text(text, [text, "네 네"], [(0, 5000), (5000, 6000)]) == [text, ""]


def test_no_guides_no_pieces():
    assert split_text("가 나", [], []) == []
