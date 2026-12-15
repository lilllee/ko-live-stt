"""Substitution and insertion errors of the live sessions sorted into types, plus kocer next to the usual CER.

  envs/analysis/bin/python scripts/error_types.py OUT_DIR CONFIG.json

CONFIG is the missing-word analysis config (results/missing_analysis/config.json: vtt, window, session, diar_probs,
alternative transcripts). The alignment is the same one (scripts/missing_analysis.align over the same normalised,
space-free text), so its substitutions and insertions add up to the official CER's.

An error span = a run of consecutive non-matching alignment ops. Each span with a substituted or inserted character
gets flags, then one primary type by priority (FLAG_ORDER). Its substituted and inserted characters are counted under
that type. Flags (ref words / hyp tokens = the whole words the span touches):
  num        a touched word was written with digits in the subtitle or the transcript (the text normaliser spells
             digits out, so this is checked on the raw words)
  latin      a touched word has Latin letters (English words, abbreviations)
  filler     only inserted tokens, each a backchannel / filler word or a repeat of its neighbour (stutter included)
  contract   the two sides are the same words up to a colloquial contraction (그러면/그럼, 이야기/얘기, ...) or Kiwi
             analyses them into the same morphemes
  particle   Kiwi finds the same content morphemes on both sides; only particles / endings / suffixes differ
  proper     a touched subtitle word contains a proper noun (Kiwi NNP; Kiwi also tags unknown nouns NNP) -> review
  soundalike content nouns (NNG/NNP) differ but sound alike (jamo similarity >= 0.5; loanword spellings, names) -> review
  halluc     only inserted tokens (not fillers) where the diarizer hears no voice (voiced < 20 % of the span)
  halluc_q   only inserted tokens (>= 4 chars, not fillers) that neither alternative transcript has nearby (< 60 % of
             the characters found in order, by longest common subsequence, in the alternative around that place)
             -> review
  subtitle   both alternative transcripts (qwen_ko, cohere 30 s re-transcription) have our words there (>= 70 % of
             the characters found in order) and miss the subtitle's -> the subtitle may be edited, shortened or wrong
             -> review. The probe is the inserted text when whole tokens were inserted, otherwise the touched
             transcript words; a span with only insertions needs >= 3 inserted characters (1-2 are found by chance)
  edge       the span lies before the first subtitle cue of the window or after the last one (cues are kept when
             they start inside the window, so the hypothesis has speech the cut subtitles do not)
  overlap    the span's time window has >= 160 ms of two-speaker frames (p1 0.5 / p2 0.5), against a control rate
             measured on windows of the same number of frames around correctly transcribed characters
Writes OUT_DIR/report.json, report.md, spans.csv (every span), review.csv (spans to check by ear/eye).
"""
import csv
import json
import os
import random
import re
import sys
import unicodedata

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.textnorm import edit_distance, normalize  # noqa: E402
from scripts.missing_analysis import (A_DEFAULT, BACKCHANNEL, FRAME_MS, align, frames, hypothesis,  # noqa: E402
                                      overlap_frames, reference, session_finals)
from scripts.sub_cer import parse_subs  # noqa: E402

FILLERS = BACKCHANNEL | {"어", "음", "아", "그", "저", "막", "이제", "인제", "뭐", "좀", "약간", "그냥", "되게", "이렇게",
                         "저기", "에", "자", "뭔가", "이게", "그게", "아니", "예", "네", "응", "에이", "아이", "오"}
CONTRACTIONS = [("그러면", "그럼"), ("그런데", "근데"), ("그러니까", "그니까"), ("이것", "이거"), ("그것", "그거"),
                ("저것", "저거"), ("무엇", "뭐"), ("이야기", "얘기"), ("조금", "좀"), ("그렇지", "그치"), ("그렇죠", "그쵸"),
                ("이제", "인제"), ("에서", "서"), ("하여", "해"), ("되어", "돼"), ("나는", "난"), ("너는", "넌"),
                ("저는", "전"), ("거는", "건"), ("것은", "건"), ("것이", "게"), ("것을", "걸"), ("것", "거"),
                ("하고", "랑"), ("이라고", "이라구"), ("하고", "하구"), ("가지고", "갖고"), ("그래서", "그래가지고"),
                ("어서", "어가지고"), ("아서", "아가지고"), ("해서", "해가지고"), ("면은", "면"), ("요", "")]
FLAG_ORDER = ["edge", "num", "latin", "filler", "contract", "particle", "proper", "soundalike", "halluc", "halluc_q",
              "subtitle", "overlap"]
TYPES = {"edge": "평가 구간 경계(자막 잘림)", "num": "숫자·단위", "latin": "외래어·영문 약어", "filler": "자막이 생략한 맞장구·반복", "contract": "구어체 축약",
         "particle": "조사·어미 차이", "proper": "고유명사", "soundalike": "발음 유사 명사(외래어·고유명사 후보)",
         "halluc": "실제 환각", "halluc_q": "환각 의심", "subtitle": "자막 오류 의심", "overlap": "겹친 발화 영향"}
REVIEW = {"proper", "soundalike", "halluc_q", "subtitle"}
UNKNOWN = "원인 불명"


# ---------------------------------------------------------------- pure helpers

def error_spans(ops) -> list:
    """Runs of consecutive non-eq ops: [{"k0","k1" (op indices), "sub","ins","del","ref_idx","hyp_idx"}]."""
    out, cur = [], None
    for k, (op, i, j) in enumerate(ops):
        if op == "eq":
            cur = None
            continue
        if cur is None:
            cur = {"k0": k, "k1": k, "sub": 0, "ins": 0, "del": 0, "ref_idx": [], "hyp_idx": []}
            out.append(cur)
        cur["k1"] = k
        cur[{"sub": "sub", "ins": "ins", "del": "del"}[op]] += 1
        if i is not None:
            cur["ref_idx"].append(i)
        if j is not None:
            cur["hyp_idx"].append(j)
    return out


_JAMO = {}


def jamo(s: str) -> str:
    """Sound-ish letters: syllables split into jamo, a final consonant written like the same initial one (맨유 ~ 메뉴),
    the silent initial ㅇ dropped."""
    out = []
    for c in unicodedata.normalize("NFD", s):
        name = unicodedata.name(c, "")
        if name == "HANGUL CHOSEONG IEUNG":
            continue
        key = re.sub(r"^HANGUL (CHOSEONG|JONGSEONG|JUNGSEONG) ", "", name) if name.startswith("HANGUL ") else c
        out.append(_JAMO.setdefault(key, chr(0xE000 + len(_JAMO))))
    return "".join(out)


def jamo_sim(a: str, b: str) -> float:
    ja, jb = jamo(a), jamo(b)
    return 1 - edit_distance(ja, jb) / max(1, len(ja), len(jb))


def contraction(ref: str, hyp: str) -> bool:
    """Same words up to one listed colloquial contraction, applied on either side."""
    if ref == hyp:
        return False
    for a, b in CONTRACTIONS:
        for x, y in ((ref, hyp), (hyp, ref)):
            if a in x and x.replace(a, b, 1) == y:
                return True
    return False


def is_repeat(tokens, idx) -> bool:
    """Every token at idx repeats its neighbour (or a run of 1-3 tokens next to it), or is the start of the next word
    (a stutter: 그 그러니까)."""
    for k in idx:
        ok = False
        for n in (1, 2, 3):
            seg = tokens[k:k + n]
            if len(seg) == n and (tokens[k + n:k + 2 * n] == seg or tokens[max(0, k - n):k] == seg):
                ok = True
                break
        if not ok and k + 1 < len(tokens) and len(tokens[k]) < len(tokens[k + 1]) and tokens[k + 1].startswith(tokens[k]):
            ok = True
        if not ok:
            return False
    return bool(idx)


def fillers_only(tokens) -> bool:
    def one(t):
        return t in FILLERS or any(t == x * r for x in FILLERS for r in (2, 3))
    return bool(tokens) and all(one(t) for t in tokens)


def primary(flags) -> tuple:
    """(type name, needs review) of the first flag set in FLAG_ORDER; 원인 불명 when none is. The alternative ASRs
    agreeing with us says nothing about the subtitle inside an overlap (they all follow the louder voice)."""
    for f in FLAG_ORDER:
        if flags.get(f) and not (f == "subtitle" and flags.get("overlap")):
            return TYPES[f], f in REVIEW
    return UNKNOWN, False


class Morph:
    """Kiwi (kiwipiepy, Apache-2.0) morphemes of a few words."""
    CONTENT = ("NN", "NP", "NR", "VV", "VA", "VX", "VCN", "MM", "MAG", "MAJ", "IC", "XR", "SL", "SH", "SN")

    def __init__(self):
        from kiwipiepy import Kiwi
        self.k = Kiwi()
        self.cache = {}

    def morphs(self, text: str) -> list:
        if text not in self.cache:
            self.cache[text] = [(t.form, t.tag) for t in self.k.tokenize(text)]
        return self.cache[text]

    def kind(self, ref: str, hyp: str) -> str:
        """"same" (same morphemes: a spelling / contraction variant), "functional" (same content morphemes, only
        particles / endings / suffixes differ) or "lexical"."""
        a, b = self.morphs(ref), self.morphs(hyp)
        if a == b:
            return "same"
        ca = [f for f, t in a if t.startswith(self.CONTENT)]
        cb = [f for f, t in b if t.startswith(self.CONTENT)]
        return "functional" if ca == cb and ca else "lexical"

    def has_proper(self, text: str) -> bool:
        return any(t == "NNP" for _, t in self.morphs(text))

    def content_nouns(self, text: str) -> list:
        return [f for f, t in self.morphs(text) if t in ("NNG", "NNP")]


# ---------------------------------------------------------------- per video

def raw_words(texts) -> list:
    """Normalised words of whitespace tokens with the raw token they came from (digits / letters flags, token index
    "ti", "first" = first normalised word of its token)."""
    out, ti = [], -1
    for text in texts:
        for tok in text.split():
            ti += 1
            for q, w in enumerate(normalize(tok).split()):
                out.append({"w": w, "raw": tok, "num": bool(re.search(r"\d", tok)),
                            "latin": bool(re.search(r"[A-Za-z]", tok)), "ti": ti, "first": q == 0})
    return out


def raw_tokens(texts) -> list:
    return [tok for text in texts for tok in text.split()]


def anchor_chunks(ops, rw, hw, rtoks, htoks, min_eq=8, min_chars=150) -> list:
    """(reference raw text, hypothesis raw text) pieces cut where the alignment starts a run of >= min_eq matching
    characters at the start of a raw token on both sides, at least min_chars reference characters apart. The best
    alignment passes through every cut, so per-piece edit distances add up to the whole text's. kocer aligns in pure
    Python and re-aligns per number spelling, which does not finish on a 10-minute transcript in one piece."""
    rc2w, hc2w = char_to_word(rw), char_to_word(hw)
    cuts, last = [(0, 0)], 0
    for k, (op, i, j) in enumerate(ops):
        if op != "eq" or i - last < min_chars:
            continue
        a, b = rc2w[i], hc2w[j]
        if (i and rc2w[i - 1] == a) or (j and hc2w[j - 1] == b) or not (rw[a]["first"] and hw[b]["first"]):
            continue
        if (a and (rw[a - 1]["num"] or rw[a - 1]["latin"])) or (b and (hw[b - 1]["num"] or hw[b - 1]["latin"])):
            continue                     # kocer reads a number together with the counter after it (3 층 = 세 층)
        run = ops[k:k + min_eq]
        if len(run) < min_eq or any(o[0] != "eq" for o in run):
            continue
        cuts.append((rw[a]["ti"], hw[b]["ti"]))
        last = i
    cuts.append((len(rtoks), len(htoks)))
    return [(" ".join(rtoks[a:c]), " ".join(htoks[b:d])) for (a, b), (c, d) in zip(cuts, cuts[1:])]


def char_to_word(words) -> list:
    out = []
    for k, w in enumerate(words):
        out += [k] * len(w["w"])
    return out


def lcs_matched(a: str, b: str) -> np.ndarray:
    """Per character of b: matched by a longest-common-subsequence alignment with a (no substitutions, so a short b
    against a long a is not forced onto a's characters)."""
    n, m = len(a), len(b)
    out = np.zeros(m, bool)
    if not n or not m:
        return out
    A = np.frombuffer(a.encode("utf-32-le"), np.uint32)
    B = np.frombuffer(b.encode("utf-32-le"), np.uint32)
    L = np.zeros((n + 1, m + 1), np.int32)
    for i in range(1, n + 1):
        row = np.maximum(L[i - 1, 1:], np.where(B == A[i - 1], L[i - 1, :-1] + 1, 0))
        L[i, 1:] = np.maximum.accumulate(row)
    i, j = n, m
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1] and L[i, j] == L[i - 1, j - 1] + 1:
            out[j - 1] = True; i -= 1; j -= 1
        elif L[i - 1, j] >= L[i, j - 1]:
            i -= 1
        else:
            j -= 1
    return out


def found_in(text: str, window: str) -> float:
    """Share of text's characters found in order in window (LCS; 0 for empty text)."""
    if not text or not window:
        return 0.0
    return float(lcs_matched(window, text).mean())


def span_words(s, ops, rc2w, hc2w, hyp_text) -> tuple:
    """(reference words, hypothesis words, wholly inserted hypothesis words, inserted text) of an error span.
    An insertion inside a word (싶으면 -> 싶으면은) is compared with the subtitle word the rest of that word matched,
    and only its inserted characters count as inserted text."""
    hwi = sorted({hc2w[j] for j in s["hyp_idx"]})
    ins_js = {j for op, _, j in ops[s["k0"]:s["k1"] + 1] if op == "ins"}
    chars = {k: [j for j in range(len(hc2w)) if hc2w[j] == k] for k in hwi} if hwi else {}
    ins_tok = [k for k in hwi if set(chars[k]) <= ins_js]
    partial = [k for k in hwi if k not in ins_tok]
    rwi = sorted({rc2w[i] for i in s["ref_idx"]})
    if not rwi and partial:
        lo, hi = max(0, s["k0"] - 60), min(len(ops), s["k1"] + 61)
        rwi = sorted({rc2w[i] for op, i, j in ops[lo:hi] if op == "eq" and hc2w[j] in partial})
    ins_text = "".join(hyp_text[j] for k in ins_tok for j in chars[k]) if ins_tok else \
        "".join(hyp_text[j] for j in sorted(ins_js))
    return rwi, hwi, ins_tok, ins_text


def alt_window(ref2alt, alt, i0, i1, margin=15):
    a = ref2alt[max(0, min(i0, len(ref2alt) - 1))]
    b = ref2alt[max(0, min(i1, len(ref2alt) - 1))]
    return alt[max(0, a - margin):b + margin]


def analyse(cfg, morph) -> dict:
    with open(cfg["vtt"], encoding="utf-8-sig") as f:
        cues = parse_subs(f.read(), cfg["from_s"], cfg["to_s"])
    for c in cues:
        c["start_s"] -= cfg["from_s"]; c["end_s"] -= cfg["from_s"]
    kept = [f for f in session_finals(cfg["session"]) if (f.get("text") or "").strip()]
    R, H = reference(cues), hypothesis(kept)
    rw, hw = raw_words(c["text"] for c in cues), raw_words(f["text"] for f in kept)
    assert "".join(w["w"] for w in rw) == R["text"] and "".join(w["w"] for w in hw) == H["text"]
    rc2w, hc2w = char_to_word(rw), char_to_word(hw)
    ops = align(R["text"], H["text"])
    counts = {k: sum(op == k for op, _, _ in ops) for k in ("sub", "del", "ins")}
    P = np.load(cfg["diar_probs"])
    nF = len(P)
    ov = overlap_frames(P, A_DEFAULT[0], A_DEFAULT[1])
    voiced = P.max(1) >= 0.5
    alts = {}
    for name, path in (cfg.get("alts") or {}).items():
        with open(path, encoding="utf-8") as fh:
            alt = normalize(fh.read()).replace(" ", "")
        aops = align(R["text"], alt)
        ref2alt, has, last = [0] * len(R["text"]), np.zeros(len(R["text"]), bool), 0
        for op, i, j in aops:
            if j is not None:
                last = j
            if i is not None:
                ref2alt[i] = last
                has[i] = op == "eq"
        alts[name] = (alt, ref2alt, has)
    htoks = [w["w"] for w in hw]
    # cues are kept when they START inside the window, so speech before the first cue / after the last one has no
    # subtitle: hypothesis text there is an artefact of the cut
    first_ms, last_ms = 1000 * cues[0]["start_s"] + 300, 1000 * cues[-1]["end_s"]
    out = []
    for s in error_spans(ops):
        if not (s["sub"] or s["ins"]):
            continue
        rwi, hwi, ins_tok, ins_text = span_words(s, ops, rc2w, hc2w, H["text"])
        prev_i = next((ops[k][1] for k in range(s["k0"] - 1, -1, -1) if ops[k][1] is not None), 0)
        next_i = next((ops[k][1] for k in range(s["k1"] + 1, len(ops)) if ops[k][1] is not None), len(R["text"]) - 1)
        ref_w = " ".join(rw[k]["w"] for k in rwi)
        hyp_w = " ".join(hw[k]["w"] for k in hwi)
        js = s["hyp_idx"]
        t0 = min(H["t0"][j] for j in js) if js else R["t"][prev_i]
        t1 = max(H["t1"][j] for j in js) if js else R["t"][next_i]
        only_ins = s["sub"] == 0 and s["del"] == 0
        fa, fb = frames(min(t0, t1) - FRAME_MS, max(t0, t1) + FRAME_MS, nF)
        if fb - fa < 3:
            c = (t0 + t1) / 2
            fa, fb = frames(c - 120 - FRAME_MS, c + 120 + FRAME_MS, nF)
        vfrac = float(voiced[fa:fb].mean()) if fb > fa else 0.0
        fl = {f: False for f in FLAG_ORDER}
        fl["num"] = any(rw[k]["num"] for k in rwi) or any(hw[k]["num"] for k in hwi)
        fl["latin"] = any(rw[k]["latin"] for k in rwi) or any(hw[k]["latin"] for k in hwi)
        whole_ins = only_ins and ins_tok and len(ins_tok) == len(hwi)
        fl["filler"] = bool(whole_ins and (fillers_only([htoks[k] for k in ins_tok]) or is_repeat(htoks, ins_tok)))
        rj, hj = ref_w.replace(" ", ""), hyp_w.replace(" ", "")
        kind = morph.kind(ref_w, hyp_w) if ref_w and hyp_w else "lexical"
        fl["contract"] = bool(ref_w and hyp_w and (contraction(rj, hj) or kind == "same"))
        fl["particle"] = kind == "functional"
        fl["proper"] = bool(ref_w) and morph.has_proper(ref_w)
        rn, hn = morph.content_nouns(ref_w) if ref_w else [], morph.content_nouns(hyp_w) if hyp_w else []
        fl["soundalike"] = bool(rn and hn and rn != hn and jamo_sim("".join(rn), "".join(hn)) >= 0.5)
        not_filler = whole_ins and not fl["filler"]
        fl["halluc"] = bool(not_filler and len(ins_text) >= 2 and vfrac < 0.2)
        probe = ins_text if whole_ins else hj
        found = {n: round(found_in(probe, alt_window(r2a, a, s["ref_idx"][0] if s["ref_idx"] else prev_i,
                                                      s["ref_idx"][-1] if s["ref_idx"] else next_i,
                                                      margin=15 + len(probe))), 2)
                 for n, (a, r2a, _) in alts.items()}
        near = {n: v >= 0.7 for n, v in found.items()}
        fl["halluc_q"] = bool(not_filler and len(ins_text) >= 4 and alts and all(v < 0.6 for v in found.values()))
        ref_missing_in_alts = all((not has[s["ref_idx"]].mean() >= 0.5) if s["ref_idx"] else True
                                  for _, _, has in alts.values())
        fl["subtitle"] = bool(alts and all(near.values()) and hj and ref_missing_in_alts and not fl["filler"]
                              and (not only_ins or len(ins_text) >= 3))     # 1-2 syllables are found by chance
        fl["overlap"] = int(ov[fa:fb].sum()) * FRAME_MS >= A_DEFAULT[2]
        fl["edge"] = max(t0, t1) <= first_ms or min(t0, t1) >= last_ms
        cls, review = primary(fl)
        out.append({"video": cfg["name"], "from_s": cfg["from_s"], "t0_ms": round(min(t0, t1)), "t1_ms": round(max(t0, t1)),
                    "sub": s["sub"], "ins": s["ins"], "del": s["del"], "type": cls, "review": review,
                    "ref_words": ref_w, "hyp_words": hyp_w, "inserted": ins_text, "voiced": round(vfrac, 2),
                    "alts_have_ours": found, "morph": kind,
                    "ref_context": R["text"][max(0, prev_i - 10):prev_i + 1] + "[" +
                    "".join(R["text"][i] for i in s["ref_idx"]) + "]" + R["text"][next_i:next_i + 10],
                    "hyp_context": H["text"][max(0, (js[0] if js else 0) - 10):(js[0] if js else 0)] + "[" +
                    "".join(H["text"][j] for j in js) + "]" + H["text"][(js[-1] + 1 if js else 0):(js[-1] + 11 if js else 10)],
                    "flags": [f for f in FLAG_ORDER if fl[f]], "_frames": fb - fa})
    # control for the overlap flag: windows of the same number of frames around correctly transcribed characters
    rng = random.Random(7)
    centres = [(H["t0"][j] + H["t1"][j]) / 2 for op, _, j in ops if op == "eq"]
    hit = tot = 0
    for r in out:
        nfr = r.pop("_frames")
        n = r["sub"] + r["ins"]
        for _ in range(20):
            a = max(0, min(nF - nfr, int(rng.choice(centres) // FRAME_MS) - nfr // 2))
            hit += n * (int(ov[a:a + nfr].sum()) * FRAME_MS >= A_DEFAULT[2]) / 20
        tot += n
    return {"name": cfg["name"], "ops": counts, "ref_chars": len(R["text"]), "spans": out,
            "overlap_control_pct": round(100 * hit / max(1, tot), 1),
            "chunks": anchor_chunks(ops, rw, hw, raw_tokens(c["text"] for c in cues), raw_tokens(f["text"] for f in kept))}


def kocer_scores(chunks) -> dict:
    """Our CER and kocer (default options) summed over anchor_chunks pieces, plus kocer with fillers=True (hesitation
    sounds 음/어/아/에/그 removed from both sides; answer words such as 네 / 아니요 / 맞아요 still count) as an extra,
    secondary number."""
    import kocer
    ops, n, ours, ref_n = {"S": 0, "D": 0, "I": 0}, 0, 0, 0
    fops, fn = {"S": 0, "D": 0, "I": 0}, 0
    for r_raw, h_raw in chunks:
        r = kocer.measure(r_raw, h_raw)
        rf = kocer.measure(r_raw, h_raw, fillers=True)
        for k in ops:
            ops[k] += r.ops[k]
            fops[k] += rf.ops[k]
        n += r.ref_len
        fn += rf.ref_len
        rn, hn = normalize(r_raw).replace(" ", ""), normalize(h_raw).replace(" ", "")
        ours += edit_distance(hn, rn)
        ref_n += len(rn)
    return {"cer": round(100 * ours / ref_n, 2), "errors": ours, "ref_chars": ref_n,
            "kocer": round(100 * sum(ops.values()) / max(1, n), 2), "kocer_ops": ops, "kocer_ref_len": n,
            "kocer_fillers": round(100 * sum(fops.values()) / max(1, fn), 2), "kocer_fillers_ops": fops,
            "kocer_fillers_ref_len": fn, "pieces": len(chunks), "kocer_version": kocer.__version__}


# ---------------------------------------------------------------- report

def tally(spans) -> dict:
    by = {}
    for s in spans:
        b = by.setdefault(s["type"], {"sub": 0, "ins": 0, "spans": 0, "review": s["review"]})
        b["sub"] += s["sub"]; b["ins"] += s["ins"]; b["spans"] += 1
    flags = {}
    for s in spans:
        for f in s["flags"]:
            g = flags.setdefault(TYPES[f], {"sub": 0, "ins": 0})
            g["sub"] += s["sub"]; g["ins"] += s["ins"]
    multi = {}
    for s in spans:
        if len(s["flags"]) >= 2:
            k = "+".join(s["flags"])
            multi[k] = multi.get(k, 0) + s["sub"] + s["ins"]
    return {"by_type": by, "by_flag": flags, "multi": dict(sorted(multi.items(), key=lambda x: -x[1])[:15])}


def pooled_kocer(scores: list) -> dict:
    """kocer and kocer fillers=True over several videos: edits summed over reference lengths summed."""
    out = {}
    for key in ("kocer", "kocer_fillers"):
        ops, n = {}, 0
        for sc in scores:
            for k, x in sc[f"{key}_ops"].items():
                ops[k] = ops.get(k, 0) + x
            n += sc[f"{key}_ref_len"]
        out[key], out[f"{key}_ops"] = round(100 * sum(ops.values()) / max(1, n), 2), ops
    return out


def md(rep) -> str:
    order = [TYPES[f] for f in FLAG_ORDER] + [UNKNOWN]
    L = ["# 대체·삽입 오류 유형 (자동 분류)", "", "## 점수", "",
         "| 영상 | 기존 CER | kocer | kocer 간투어 제외 | kocer S/D/I | 정렬 S/D/I |", "|---|---|---|---|---|---|"]
    for v in rep["videos"]:
        k, o = v["scores"], v["ops"]
        L.append(f"| {v['name']} | {k['cer']} | {k['kocer']} | {k.get('kocer_fillers', '')} | "
                 f"{k['kocer_ops']['S']}/{k['kocer_ops']['D']}/{k['kocer_ops']['I']} | {o['sub']}/{o['del']}/{o['ins']} |")
    t = rep["total"]
    L.append(f"| 합계 | {t['cer']} | {t['kocer']} | {t.get('kocer_fillers', '')} | | "
             f"{t['ops']['sub']}/{t['ops']['del']}/{t['ops']['ins']} |")
    L += ["", "간투어 제외 = kocer fillers=True (음·어·아·에·그만 지움; 네·아니요·맞아요 같은 대답은 그대로 셈). 기본 지표는 "
              "기존 CER이며 이 열은 참고용으로 나란히 둔다."]
    for title, tal, scope in [("전체", rep["tally"], "합계")] + [(v["name"], v["tally"], v["name"]) for v in rep["videos"]]:
        L += ["", f"## 대표 유형 — {title}", "", "| 유형 | 대체 글자 | 삽입 글자 | 구간 수 | 확인 |", "|---|---|---|---|---|"]
        for name in order:
            b = tal["by_type"].get(name)
            if b:
                L.append(f"| {name} | {b['sub']} | {b['ins']} | {b['spans']} | {'사람 확인' if b['review'] else '자동'} |")
    L += ["", "## 조건별(중복 포함) 글자 수 — 전체", "", "| 조건 | 대체 | 삽입 |", "|---|---|---|"]
    for name, g in rep["tally"]["by_flag"].items():
        L.append(f"| {name} | {g['sub']} | {g['ins']} |")
    L += ["", "## 여러 조건이 겹친 구간(대체+삽입 글자)", ""] + [f"- {k}: {n}" for k, n in rep["tally"]["multi"].items()]
    L += ["", "## 겹침 대조", ""] + [f"- {v['name']}: 오류 글자 중 겹침 구간 {v['overlap_pct']}% / 같은 폭 정답 글자 대조 "
                                   f"{v['overlap_control_pct']}%" for v in rep["videos"]]
    return "\n".join(L) + "\n"


def main(argv):
    out_dir, cfg_path = argv[1], argv[2]
    os.makedirs(out_dir, exist_ok=True)
    with open(cfg_path) as f:
        cfgs = json.load(f)
    morph = Morph()
    videos, allspans = [], []
    tot_err = tot_ref = 0
    tot_ops = {"sub": 0, "del": 0, "ins": 0}
    scores = []
    for cfg in cfgs:
        res = analyse(cfg, morph)
        sc = kocer_scores(res["chunks"])
        sp = res["spans"]
        n = sum(s["sub"] + s["ins"] for s in sp)
        ovp = round(100 * sum(s["sub"] + s["ins"] for s in sp if "overlap" in s["flags"]) / max(1, n), 1)
        videos.append({"name": res["name"], "ops": res["ops"], "ref_chars": res["ref_chars"], "scores": sc,
                       "tally": tally(sp), "overlap_pct": ovp, "overlap_control_pct": res["overlap_control_pct"]})
        allspans += sp
        tot_err += sum(res["ops"].values()); tot_ref += res["ref_chars"]
        for k in tot_ops:
            tot_ops[k] += res["ops"][k]
        scores.append(sc)
    rep = {"videos": videos, "tally": tally(allspans),
           "total": {"cer": round(100 * tot_err / tot_ref, 2), "ops": tot_ops, **pooled_kocer(scores)}}
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(md(rep))
    cols = ["video", "t0_ms", "t1_ms", "type", "review", "sub", "ins", "del", "ref_words", "hyp_words", "inserted",
            "ref_context", "hyp_context", "voiced", "morph", "flags", "alts_have_ours"]
    with open(os.path.join(out_dir, "spans.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for s in allspans:
            w.writerow([s[c] if not isinstance(s[c], (list, dict)) else json.dumps(s[c], ensure_ascii=False) for c in cols])
    rng = random.Random(3)
    review = [s for s in allspans if s["review"]]
    for t in {s["type"] for s in allspans if not s["review"]}:       # spot checks of the automatic types
        pool = [s for s in allspans if s["type"] == t]
        review += rng.sample(pool, min(8, len(pool)))
    with open(os.path.join(out_dir, "review.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video", "clip_time", "video_time", "type", "why", "ref_words", "hyp_words", "ref_context",
                    "hyp_context", "사람_판정"])
        for s in sorted(review, key=lambda s: (s["video"], s["t0_ms"])):
            mm, ss = divmod(s["t0_ms"] // 1000, 60)
            vm, vs = divmod(int(s["from_s"]) + s["t0_ms"] // 1000, 60)
            w.writerow([s["video"], f"{mm}:{ss:02d}", f"{vm}:{vs:02d}", s["type"], "검토 대상" if s["review"] else "자동 분류 표본",
                        s["ref_words"], s["hyp_words"], s["ref_context"], s["hyp_context"], ""])
    print(md(rep))


if __name__ == "__main__":
    main(sys.argv)
