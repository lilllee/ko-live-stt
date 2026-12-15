"""Number expressions in Korean meeting text (scripts/ko_numbers.py): digits and spelled-out numbers reach the same
value, and common words that only look like numbers are left alone."""
from scripts.ko_numbers import extract


def values(text):
    return [n["value"] for n in extract(text)]


def test_arabic_digits_with_separators_decimals_and_percent():
    assert values("예산은 1,000원에서 3.5배 늘었고 10% 줄었어요") == [1000, 3.5, 10]
    assert values("2026년 3월 15일 10시30분") == [2026, 3, 15, 10, 30]
    assert values("1:1 미팅 10:30") == [1, 1, 10, 30]                # a digit is never the counter of the one before


def test_sino_korean_words_with_counters():
    assert values("삼십 분 뒤에 이천이십육 년 계획을 봐요") == [30, 2026]
    assert values("십 퍼센트 삼점오 배 이십일일") == [10, 3.5, 21]


def test_native_korean_words_need_a_counter():
    assert values("세 명이 열두 시 반에 스무 살") == [3, 12, 20]
    assert values("스물 다섯 명") == [25]
    assert values("네 그렇죠 세 시작할게요") == []           # 네 = yes, 세 without a counter


def test_digits_and_words_reach_the_same_value():
    for a, b in (("3,500원이요", "삼천오백 원이요"), ("1억 2천만 원", "일억 이천만 원"), ("30분", "삼십분"),
                 ("3명", "세 명"), ("10%", "십 프로"), ("5만 원", "오만 원"), ("120,000,000원", "일억이천만원")):
        assert values(a) == values(b) != [], (a, b)


def test_counter_is_kept_and_percent_is_one_counter():
    ns = extract("삼십 분 그리고 10프로")
    assert [(n["value"], n["counter"]) for n in ns] == [(30, "분"), (10, "퍼센트")]
    assert ns[0]["text"] == "삼십 분"


def test_words_that_only_look_like_numbers():
    text = "이번 주에 이건 구조를 바꾸고 오늘 일이 많아서 이분이 오시면 사장님께 이 사람 이야기 일단 이만 하죠 조사는 천천히"
    assert values(text) == []


def pairs(text):
    return [(n["value"], n["counter"]) for n in extract(text)]


def test_day_counter_after_digits_is_not_read_as_another_digit():          # 20일 is not 이십일 = 21
    assert values("10일") == [10]
    assert pairs("10월 20일") == [(10, "월"), (20, "일")]
    assert values("납기는 20일") != values("납기는 21일")
    assert pairs("이십 일 이내 삼십 일 십 일 뒤") == [(20, "일"), (30, "일"), (10, "일")]
    assert pairs("십일 월 11일") == [(11, "월"), (11, "일")]


def test_spaced_magnitudes_multiply_and_digit_tokens_stay_apart():
    assert values("삼 만 원") == [30000] and values("삼 천 원") == [3000] and values("오 만 원") == [50000]
    assert values("3 만 원") == [30000] and values("삼 십 오") == [35]
    assert values("100 8장") == [100, 8]


def test_identifiers_are_not_numbers():
    assert values("Qwen3 GPT-4 A4 5G COVID-19 010-1234-5678 2026-12-14 H100 8장") == [8]


def test_digit_and_word_forms_are_read_alike():
    assert values("이 명이 와요") == values("2명이 와요") == [2]
    assert values("이 사람") == [] and values("2 사람") == [2]        # kept on purpose: 이 + 사람/분/번 ... is "this"
