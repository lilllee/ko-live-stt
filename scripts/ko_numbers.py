"""Number expressions in Korean text and their values, to check that numbers survive transcription
(scripts/meeting_eval.py). Digits and words reach the same value: 3,500원 = 삼천오백 원, 30분 = 삼십 분, 3명 = 세 명,
10% = 십 퍼센트 = 십 프로, 1억 2천만 = 일억 이천만, 3 만 원 = 삼만 원.

Tokens are split at whitespace. A token with Latin letters and digits or with digit-digit (Qwen3, GPT-4, 5G, H100,
010-1234-5678, 2026-12-14) is a name, not an amount, and skipped. Digits are read from the token itself (20일 = 20 and
the counter 일, never 이십일 = 21) with any magnitude written after them (3천, 2천만); words go through
common/textnorm.normalize. Then
  Sino-Korean  one well-formed number (삼십, 이천이십육, 삼점오; 이삼, 천천 are not). Numbers in a row join when the
               first ends in a magnitude or the next starts with one (일억 이천만, 삼 십 오, 삼 만); separate digit
               tokens never join (100 8장), and a lone 일 after a number is the day counter (이십 일 이내 = 20일).
               Written in words, a single syllable without a magnitude (삼, 일) needs a counter (삼 분, 일 년).
  native       한/두/세/네/스무, 열두, 서른 ... only with a counter (세 명, 열두 시): 네 alone is "yes".
Words that only look like numbers (이번, 이건, 구조, 사장 ...) and 이 + a counter in the next token that reads as
"this ..." (이 사람, 이 분, 이 번) are skipped; the same in digits (2분, 2 사람) counts. Limits: digit strings read one
by one (phone numbers, 010...), native numbers without a counter (하나, 둘) and numbers with Latin units (10kg, 16GB)
are not found."""
import os
import re
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.textnorm import normalize  # noqa: E402

DIGIT = {"영": 0, "일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "륙": 6, "칠": 7, "팔": 8, "구": 9}
SMALL = {"십": 10, "백": 100, "천": 1000}
BIG = {"만": 10 ** 4, "억": 10 ** 8, "조": 10 ** 12}
SINO = set(DIGIT) | set(SMALL) | set(BIG) | {"점"}
TENS = {"스물": 20, "스무": 20, "서른": 30, "마흔": 40, "예순": 60, "일흔": 70, "여든": 80, "아흔": 90, "열": 10, "쉰": 50}
UNITS = {"하나": 1, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "한": 1, "둘": 2, "두": 2, "셋": 3, "세": 3,
         "석": 3, "넷": 4, "네": 4, "넉": 4}
COUNTERS = sorted({"명", "개", "년", "년도", "월", "일", "주", "주년", "주차", "주일", "시", "시간", "분", "분기", "초", "원",
                   "달러", "번", "번째", "살", "세", "층", "장", "권", "대", "배", "회", "회차", "차", "위", "등", "점", "곳",
                   "달", "잔", "병", "마리", "쪽", "페이지", "인", "호", "건", "개월", "개국", "학년", "학기", "퍼센트",
                   "프로", "가지", "군데", "차례", "사람", "평", "킬로", "키로", "미터", "그램", "톤"}, key=len, reverse=True)
NATIVE_COUNTERS = sorted({"명", "개", "시", "시간", "번", "번째", "살", "분", "가지", "대", "장", "권", "달", "주", "잔",
                          "병", "마리", "군데", "곳", "차례", "배", "사람", "개월", "해", "바퀴", "줄", "통"},
                         key=len, reverse=True)
ALIAS = {"프로": "퍼센트"}
PARTICLES = ("이", "가", "은", "는", "을", "를", "에", "의", "도", "만", "까지", "부터", "쯤", "정도", "씩", "째", "로",
             "으로", "와", "과", "랑", "하고", "나", "요", "입니다", "예요", "고", "면", "라", "동안", "내", "안", "전",
             "후", "뒤", "짜리", "가량", "여", "남짓", "밖에", "간", "들", "경", "께", "뿐", "인", "죠", "지")
# number + counter pairs that are ordinary words when written in letters (이번, 이분, 구분, 사장, 오시면 ...)
STOP_PAIR = {("이", "번"), ("이", "분"), ("이", "건"), ("이", "점"), ("이", "곳"), ("이", "달"), ("이", "대"), ("이", "쪽"),
             ("이", "시간"), ("이", "사람"), ("구", "분"), ("일", "시"), ("일", "원"), ("일", "대"), ("일", "명"),
             ("사", "장"), ("사", "원"), ("사", "회"), ("사", "건"), ("사", "명"), ("사", "인"), ("사", "번"), ("오", "시"),
             ("오", "세"), ("오", "차"), ("영", "원"), ("천", "장"), ("만", "세"), ("만", "점"), ("만", "일"),
             ("조", "건"), ("조", "회"), ("조", "차"), ("조", "명"), ("조", "장"), ("조", "달"), ("조", "원"),
             ("세", "대"), ("한", "대")}
STOP_BARE = {"구조", "이만", "일만", "천만", "일조", "사조", "오만"}       # without a counter: 구조를, 이만 하죠, 천만에요
BIG_DIGIT = re.compile(r"^[만억조][영일이삼사오육칠팔구]$")               # 조사, 만사: words, not 10^12 + 4
# counters after a spaced 이 that make it "this" (이 사람, 이 분, 이 번, 이 층); 이 명, 이 년, 이 개월 stay numbers
THIS = {"사람", "분", "번", "번째", "건", "점", "곳", "달", "대", "쪽", "시간", "시", "주", "주일", "주차", "일", "장", "차",
        "회", "회차", "차례", "가지", "층", "페이지"}
MAG = set(SMALL) | set(BIG)
IDENT = re.compile(r"[A-Za-z].*\d|\d.*[A-Za-z]|\d-\d")       # Qwen3, 5G, GPT-4, 010-1234-5678, 2026-12-14
DIGITS = re.compile(r"\d+(?:\.\d+)?")


def sino_value(s: str):
    """'이천이십육' -> 2026, '삼점오' -> 3.5, '만' -> 10000; None unless s is one well-formed Sino-Korean number."""
    if "점" in s:
        whole, frac = s.split("점", 1)
        w = sino_value(whole) if whole else None
        if w is None or isinstance(w, float) or not frac or any(c not in DIGIT for c in frac):
            return None
        return float(f"{w}.{''.join(str(DIGIT[c]) for c in frac)}")
    total, group, digit, last_small, last_big = 0, 0, None, 10 ** 5, 10 ** 13
    for c in s:
        if c in DIGIT:
            if digit is not None:
                return None                                   # 이삼, 일일: two numbers, not one
            digit = DIGIT[c]
        elif c in SMALL:
            if SMALL[c] >= last_small or digit == 0:
                return None
            group += (1 if digit is None else digit) * SMALL[c]
            last_small, digit = SMALL[c], None
        elif c in BIG:
            if BIG[c] >= last_big:
                return None
            group += digit or 0
            total += (group or 1) * BIG[c]
            group, digit, last_small, last_big = 0, None, 10 ** 5, BIG[c]
        else:
            return None
    return total + group + (digit or 0) if s else None


def _tail_ok(rest: str) -> bool:
    return not rest or rest.startswith(PARTICLES)


def _counter(rest: str, counters=COUNTERS):
    """The counter rest starts with (canonical), if what follows it is nothing or a particle."""
    for c in counters:
        if rest.startswith(c) and _tail_ok(rest[len(c):]):
            return ALIAS.get(c, c)
    return None


def _run(s: str) -> str:
    i = 0
    while i < len(s) and s[i] in SINO:
        i += 1
    return s[:i]


def _head(tok):
    """(numeral, rest) at the start of a token: a digit token's own number, else the longest well-formed prefix."""
    if tok["num"] is not None:
        return (tok["num"], tok["s"][len(tok["num"]):]) if sino_value(tok["num"]) is not None else None
    run = _run(tok["s"])
    for n in range(len(run), 0, -1):
        if sino_value(run[:n]) is not None:
            return run[:n], tok["s"][n:]
    return None


def _joins(num, is_open, tok):
    """(numeral, rest) of tok when it continues the number num (일억 + 이천만, 삼 + 십, 삼십 + 오), else None."""
    h = _head(tok)
    if not h or "점" in num + h[0] or sino_value(num + h[0]) is None:
        return None
    if tok["num"] is None and h[0] == "일":
        return None                                       # 이십 일 이내: the day counter, not 21
    if not (is_open or (tok["num"] is None and h[0][0] in MAG)):
        return None                                       # 100 8장, 이 삼: two numbers
    return h if (_tail_ok(h[1]) or _counter(h[1])) else None


def _sino_at(toks, i):
    """(value, counter, next index) for a Sino-Korean number starting at token i, or None."""
    t = toks[i]
    if t["num"] is not None:
        cands = [len(t["num"])] if sino_value(t["num"]) is not None else []
    else:
        cands = range(len(_run(t["s"])), 0, -1)
    for n in cands:
        num, rest = t["s"][:n], t["s"][n:]
        if sino_value(num) is None:
            continue
        first, j, dig = num, i + 1, t["dig"]
        is_open = t["open"] if dig else num[-1] in MAG
        while not rest and j < len(toks):
            h = _joins(num, is_open, toks[j])
            if h is None:
                break
            num, rest, dig = num + h[0], h[1], dig or toks[j]["dig"]
            is_open = toks[j]["open"] if toks[j]["dig"] else h[0][-1] in MAG
            j += 1
        v, merged = sino_value(num), num != first
        c, from_next = _counter(rest), False
        if c is None and not rest and j < len(toks) and not toks[j]["dig"]:
            c = _counter(toks[j]["s"])
            if c is not None:
                j, from_next = j + 1, True
        if dig:
            return v, c or "", j
        if (num, c) in STOP_PAIR or (c is None and num in STOP_BARE) or BIG_DIGIT.match(num):
            continue
        if c is not None and not (from_next and num == "이" and c in THIS):
            return v, c, j
        if c is None and _tail_ok(rest) and (merged or (len(num) >= 2 and v >= 10) or isinstance(v, float)):
            return v, "", j
    return None


def _prefix(s: str, table: dict):
    for w, v in table.items():
        if s.startswith(w):
            return v, len(w)
    return 0, 0


def _native_at(toks, i):
    """(value, counter, next index) for a native Korean number + counter starting at token i, or None."""
    s = toks[i]["s"]
    t, k = _prefix(s, TENS)
    u, k2 = _prefix(s[k:], UNITS)
    if not k + k2:
        return None
    v, rest, j, word = t + u, s[k + k2:], i + 1, s[:k + k2]
    if not rest and not k2 and j < len(toks) and not toks[j]["dig"]:      # 스물 다섯 명
        u, k2 = _prefix(toks[j]["s"], UNITS)
        if k2:
            v, rest, j = v + u, toks[j]["s"][k2:], j + 1
    c = _counter(rest, NATIVE_COUNTERS)
    if c is None and not rest and j < len(toks) and not toks[j]["dig"]:
        c = _counter(toks[j]["s"], NATIVE_COUNTERS)
        if c is not None:
            j += 1
    if c is None or (word, c) in STOP_PAIR:
        return None
    return v, c, j


def _tokens(text: str):
    """([{"s": normalized text, "num": a digit token's numeral (Sino-Korean words) or None, "dig", "open": a magnitude
    was written after the digits (3천, 1억), "k": raw token index}], raw tokens) - raw tokens are for display."""
    raw = unicodedata.normalize("NFKC", text).split()
    out = []
    for k, tok in enumerate(raw):
        if IDENT.search(tok):
            continue
        t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", tok)
        for piece in re.sub(r"(?<=[^\d\s.])(?=\d)", " ", t).split():          # 10시30분 -> 10시 30분
            m = DIGITS.match(piece)
            if not m:
                out += [{"s": w, "num": None, "dig": False, "open": False, "k": k} for w in normalize(piece).split()]
                continue
            mag = re.match(r"[십백천만억조]*", piece[m.end():]).group()
            num = normalize(m.group()).replace(" ", "") + mag
            words = normalize(piece[m.end() + len(mag):]).split()
            out.append({"s": num + (words[0] if words else ""), "num": num, "dig": True, "open": bool(mag), "k": k})
            out += [{"s": w, "num": None, "dig": False, "open": False, "k": k} for w in words[1:]]
    return out, raw


def extract(text: str) -> list:
    """[{"value", "counter", "text"}] in order; value is an int, or a float for decimals; text = the raw tokens."""
    toks, raw = _tokens(text)
    out, i = [], 0
    while i < len(toks):
        r = _sino_at(toks, i) or (None if toks[i]["dig"] else _native_at(toks, i))
        if r is None:
            i += 1
            continue
        v, c, j = r
        ks = sorted({toks[x]["k"] for x in range(i, j)})
        out.append({"value": int(v) if float(v).is_integer() else v, "counter": c,
                    "text": " ".join(raw[x] for x in ks)})
        i = j
    return out
