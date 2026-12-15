"""Korean ASR scoring: text normalisation rules and character error rate (CER).

Four scores are reported for every hypothesis (all are edit distance / reference length, in characters):

  raw            no normalisation at all. Strings are only stripped at both ends. Spaces, punctuation,
                 digits and letter case all count.
  nopunct        NFKC + lowercase + punctuation/symbols removed + ALL whitespace removed. Digits are
                 left as they are ("1000년" != "천년"). This is the score the first Nemotron test used.
  norm           the "normalized CER": rules N1..N6 below, spaces KEPT (single spaces count as characters).
  norm_nospace   rules N1..N6, then all spaces removed ("공백 제외 CER").

Normalisation rules (applied identically to reference and hypothesis):
  N1  Unicode NFKC, lowercase.
  N2  Thousands separators inside numbers are dropped: "1,000" -> "1000".
  N3  "%" -> "퍼센트" ; "℃"/"°c" -> "도" ; "&" -> "앤".
  N4  Arabic numerals are spelled out with SINO-KOREAN readings:
        integers  1767 -> 천칠백육십칠, 10 -> 십, 2000000 -> 이백만, 0 -> 영   (up to 10^20)
        decimals  3.5 -> 삼점오  (digits after the point read one by one)
        a number with a leading zero or longer than 20 digits is read digit by digit (010 -> 공일공 style: 영일영)
      Limitation, stated on purpose: native-Korean readings (한 시, 두 개, 스무 살) are NOT produced. If the
      reference says "1시" and a model writes "한 시", that still counts as an error. The rule is symmetric,
      so it never favours one model.
  N5  Every character that is not a letter, a digit or Hangul is replaced by a space (punctuation, quotes,
      brackets, symbols).
  N6  Whitespace runs collapse to one space; ends are stripped.
"""
import re
import unicodedata

_DIG = "영일이삼사오육칠팔구"
_SMALL = ["", "십", "백", "천"]
_BIG = ["", "만", "억", "조", "경"]


def _four(n: int) -> str:
    out = ""
    for i, d in enumerate(reversed(f"{n:04d}")):
        d = int(d)
        if d == 0:
            continue
        out = (("" if d == 1 and i > 0 else _DIG[d]) + _SMALL[i]) + out
    return out


def int_to_korean(s: str) -> str:
    if len(s) > 20 or (len(s) > 1 and s[0] == "0"):
        return "".join(_DIG[int(c)] for c in s)
    n = int(s)
    if n == 0:
        return "영"
    parts, i = [], 0
    while n > 0:
        n, r = divmod(n, 10000)
        if r:
            g = _four(r)
            if i == 1 and r == 1:      # 10000 -> 만 (not 일만)
                g = ""
            parts.append(g + _BIG[i])
        i += 1
    return "".join(reversed(parts))


def _num(m: re.Match) -> str:
    whole, frac = m.group(1), m.group(2)
    out = int_to_korean(whole)
    if frac:
        out += "점" + "".join(_DIG[int(c)] for c in frac)
    return out


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()                        # N1
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)                          # N2
    t = t.replace("%", "퍼센트").replace("°c", "도").replace("&", " 앤 ")    # N3
    t = re.sub(r"(\d+)(?:\.(\d+))?", _num, t)                              # N4
    t = "".join(c if (c.isalnum() or c.isspace()) else " " for c in t)     # N5
    return re.sub(r"\s+", " ", t).strip()                                  # N6


def nopunct(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in t if c.isalnum())


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


VIEWS = {
    "raw": lambda s: s.strip(),
    "nopunct": nopunct,
    "norm": normalize,
    "norm_nospace": lambda s: normalize(s).replace(" ", ""),
}


def score(ref: str, hyp: str) -> dict:
    """Per-utterance edit counts for every view: {view: [errors, ref_len]}."""
    out = {}
    for k, f in VIEWS.items():
        r, h = f(ref), f(hyp)
        out[k] = [edit_distance(h, r), len(r)]
    return out


def aggregate(scores: list) -> dict:
    """Corpus CER in percent per view (sum of errors / sum of reference lengths)."""
    out = {}
    for k in VIEWS:
        e = sum(s[k][0] for s in scores)
        n = sum(s[k][1] for s in scores)
        out[k] = round(100.0 * e / max(n, 1), 3)
    return out


if __name__ == "__main__":
    for a in ["1767년에 1,000개, 3.5% 그리고 2000000년 10년 108 접시", "지난 이백만 년 동안, \"안녕\" (테스트)!", "010 번 0도 10000원 110000 100000000"]:
        print(a, "->", normalize(a))
    assert int_to_korean("1767") == "천칠백육십칠" and int_to_korean("2000000") == "이백만" and int_to_korean("10000") == "만"
    assert int_to_korean("110000") == "십일만" and int_to_korean("100000000") == "일억" and int_to_korean("10") == "십"
    print("ok")
