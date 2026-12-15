"""Phase-3 task 5: score real meeting recordings against their verbatim transcripts. Run with envs/analysis (kocer).

  envs/analysis/bin/python scripts/meeting_eval.py check REF.tsv [TERMS.tsv]       # format problems, before scoring
  envs/analysis/bin/python scripts/meeting_eval.py MANIFEST.json [MANIFEST.json ...] OUT_DIR

MANIFEST: [{"name", "split": "eval" | "tune", "ref": transcript .tsv, the hypothesis as one of
            "hyp_rows": JSON [{start_ms, end_ms, text, speaker}] (scripts/meeting_run.py writes these),
            "session": MVP session id (results/sessions), "hyp": a text file;
            "terms": optional term file (term<TAB>kind, kind = term|name|org|product, or one term per line = term),
            "model" / "mode": the system that made the hypothesis (meeting_run.py: offline | live)}]
Transcript .tsv (docs/phase3/transcript_template.tsv): speaker, start_s, end_s, text, note; tab-separated, no quoting
(a " is text). Write what was said as said
(backchannels, repeats, fillers); mark audio nobody can make out with [불명] (removed from the reference and counted).
Scores, per meeting and system, pooled per split (tuning meetings are never pooled with evaluation meetings):
  cer            common/textnorm CER (scripts/sub_cer.py), spaces removed
  kocer          kocer 0.5 defaults; kocer_fillers: fillers=True (음/어/아/에/그 removed on both sides), secondary only
  answers        yes words (네 예 응 맞아요 ...) and no words (아니요 아뇨 ...) kept apart: how many of the reference's
                 are in the transcript in the same time window, and windows where a no became only yes (or back)
  numbers        number expressions (scripts/ko_numbers.py: 3,500원 = 삼천오백 원, 3명 = 세 명) by value: recall /
                 precision over the whole meeting; windows whose numbers differ are listed as review hints
  terms          recall of the listed terms and terms written where nobody said them
                 (scripts/term_hint_eval.term_stats); terms_by_kind: the same per kind
  speakers       with labels: scripts/diar_eval.evaluate (labels vs the transcript's speakers)
  diarization    with labels: scripts/diar_eval.der (missed / false alarm / confusion, 250 ms collar, overlapped speech
                 apart, share labelled 미확인) and speaker_cer (each speaker's text vs the best-mapped label's text)
Timed hypotheses (session, hyp_rows) and transcript rows are compared in 60 s windows of their own times (both are
measured from the start of the recording); a text file is compared as one piece.
OUT_DIR must not hold an earlier meeting_eval.json. Written: meeting_eval.json (meetings, by_split for entries without
a model, by_system per model/mode), report.md (per meeting one row per model/mode, 검토 필요) and review.tsv (items for
a person to check by listening; an empty 사람_판정 = 미검증).
Recordings and transcripts stay on this machine (results/meetings/ is not committed).
"""
import argparse
import collections
import csv
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.textnorm import edit_distance, normalize  # noqa: E402
from scripts.ko_numbers import extract  # noqa: E402
from scripts.sub_cer import score_text  # noqa: E402
from scripts.term_hint_eval import read_terms, term_stats  # noqa: E402

INAUDIBLE = "[불명]"
YES = {"네", "예", "응", "네네", "예예", "맞아요", "맞습니다", "맞아"}
NO = {"아니요", "아니오", "아뇨", "아닙니다"}
WIN_MS = 60000
KINDS = ("term", "name", "org", "product")
REF_COLS = ("speaker", "start_s", "end_s", "text")
OVERLAP_TOL_MS = 250      # = the DER collar: a shorter overlap does not change the speaker scores
OVERLAP_MARK = re.compile(r"겹침(?!\s*(아님|없음))")      # "겹침 아님" is not a mark
MAX_S = 6 * 3600          # a time past 6 h is milliseconds written as seconds
SPEAKER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]{0,2}$")
REVIEW_SHOWN = 50         # review items per meeting in report.md (all of them in review.tsv)


def read_ref(path) -> list:
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):        # a quote is text
            text = (r.get("text") or "").strip()
            n = text.count(INAUDIBLE)
            rows.append({"speaker": (r.get("speaker") or "").strip(), "start_ms": round(float(r["start_s"]) * 1000),
                         "end_ms": round(float(r["end_s"]) * 1000), "inaudible": n,
                         "text": " ".join(text.replace(INAUDIBLE, " ").split()), "note": (r.get("note") or "").strip()})
    return sorted(rows, key=lambda r: r["start_ms"])


def _windowed(ref, hyp, win_ms=WIN_MS) -> list:
    by = {}
    for side, rows in ((0, ref), (1, hyp)):
        for r in rows:
            k = int((r["start_ms"] + r["end_ms"]) / 2 // win_ms)
            by.setdefault(k, ([], []))[side].append(r["text"])
    return [(k, " ".join(a), " ".join(b)) for k, (a, b) in sorted(by.items())]


def windows(ref, hyp, win_ms=WIN_MS) -> list:
    """[(reference text, hypothesis text)] per window of win_ms by each row's / final's midpoint."""
    return [(a, b) for _, a, b in _windowed(ref, hyp, win_ms)]


def _mmss(ms):
    s = int(ms // 1000)
    return f"{s // 60:02d}:{s % 60:02d}"


def window_labels(ref, hyp, win_ms=WIN_MS) -> list:
    """'mm:ss-mm:ss' of each window of windows(), for people to find the spot in the recording."""
    return [f"{_mmss(k * win_ms)}-{_mmss((k + 1) * win_ms)}" for k, _, _ in _windowed(ref, hyp, win_ms)]


def _words(text):
    return normalize(text).split()


def _flat(text):
    return normalize(text).replace(" ", "")


def _pct(a, b, nd=1):
    return round(100.0 * a / b, nd) if b else None


def answer_stats(pairs) -> dict:
    out = {"yes": {"ref": 0, "hyp_matched": 0}, "no": {"ref": 0, "hyp_matched": 0}, "flips": 0}
    for ref, hyp in pairs:
        rw, hw = _words(ref), _words(hyp)
        cnt = {k: (sum(w in s for w in rw), sum(w in s for w in hw)) for k, s in (("yes", YES), ("no", NO))}
        for k, (r, h) in cnt.items():
            out[k]["ref"] += r
            out[k]["hyp_matched"] += min(r, h)
        (ry, hy), (rn, hn) = cnt["yes"], cnt["no"]
        if (rn and not hn and hy and not ry) or (ry and not hy and hn and not rn):
            out["flips"] += 1
    return out


def _unmatched(mine, other) -> list:
    left = collections.Counter(n["value"] for n in other)
    out = []
    for n in mine:
        if left[n["value"]] > 0:
            left[n["value"]] -= 1
        else:
            out.append({"text": n["text"], "value": n["value"]})
    return out


def number_stats(pairs, labels) -> dict:
    """Numbers by value (scripts/ko_numbers.py). recall / precision over the whole meeting (multisets of values, so a
    row and a final that fall into different 60 s windows still match); per-window mismatches are review hints only."""
    rs, hs, out = collections.Counter(), collections.Counter(), {"mismatches": []}
    for lab, (ref, hyp) in zip(labels, pairs):
        rn, hn = extract(ref), extract(hyp)
        rs.update(n["value"] for n in rn)
        hs.update(n["value"] for n in hn)
        ro, ho = _unmatched(rn, hn), _unmatched(hn, rn)
        if ro or ho:
            out["mismatches"].append({"window": lab, "ref_only": ro, "hyp_only": ho})
    out.update(ref=sum(rs.values()), hyp=sum(hs.values()), matched=sum((rs & hs).values()))
    out["recall_pct"], out["precision_pct"] = _pct(out["matched"], out["ref"]), _pct(out["matched"], out["hyp"])
    return out


def term_kind_stats(terms, pairs) -> dict:
    """term_stats per kind of [(term, kind)]."""
    kinds = {}
    for t, k in terms:
        kinds.setdefault(k, []).append(t)
    return {k: term_stats(ts, pairs) for k, ts in kinds.items()}


def speaker_cer(ref, hyp, win_ms=WIN_MS) -> dict:
    """Speaker-attributed CER: per window, each reference speaker's text against the text of the hypothesis label
    mapped to that speaker (one-to-one over the whole meeting, best_map). Text of unmapped and 미확인 (None) labels
    counts as insertions, speech of unmapped speakers as deletions. Spaces removed as in cer."""
    from scripts.diar_eval import best_map

    def by_speaker(rows):
        d = {}
        for r in rows:
            k = int((r["start_ms"] + r["end_ms"]) / 2 // win_ms)
            d.setdefault(r.get("speaker") or None, {}).setdefault(k, []).append(r["text"])
        return {s: {k: _flat(" ".join(v)) for k, v in ws.items()} for s, ws in d.items()}
    R, H = by_speaker(ref), by_speaker(hyp)
    unknown = H.pop(None, {})
    size = {("r", s): sum(map(len, ws.values())) for s, ws in R.items()}
    size.update({("h", s): sum(map(len, ws.values())) for s, ws in H.items()})
    gain = {}
    for h, hw in H.items():
        for r, rw in R.items():
            cost = sum(edit_distance(hw.get(k, ""), rw.get(k, "")) for k in set(hw) | set(rw))
            gain[(h, r)] = size[("h", h)] + size[("r", r)] - cost
    m = best_map(gain, sorted(H), sorted(R))
    n = sum(v for (side, _), v in size.items() if side == "r")
    errors = sum(size.values()) + sum(map(len, unknown.values())) - sum(gain[p] for p in m.items())
    return {"errors": errors, "ref_chars": n, "speaker_cer": round(100.0 * errors / max(n, 1), 2), "mapping": m}


def kocer_pair(pairs) -> dict:
    import kocer
    d = {"kocer": [0, 0], "kocer_fillers": [0, 0]}
    for ref, hyp in pairs:
        if not ref.strip():
            if hyp.strip():                               # speech nobody transcribed in this window: insertions
                d["kocer"][0] += len(re.sub(r"\s", "", hyp))
                d["kocer_fillers"][0] += len(re.sub(r"\s", "", hyp))
            continue
        for k, kw in (("kocer", {}), ("kocer_fillers", {"fillers": True})):
            r = kocer.measure(ref, hyp, **kw)
            d[k][0] += sum(r.ops.values())
            d[k][1] += r.ref_len
    return {k: round(100.0 * e / max(n, 1), 2) for k, (e, n) in d.items()}


def hyp_rows(m) -> list:
    if m.get("hyp_rows"):
        with open(m["hyp_rows"], encoding="utf-8") as f:
            return json.load(f)
    if m.get("session"):
        from server.mvp.store import SessionStore
        us = SessionStore(os.path.join(ROOT, "results", "sessions")).utterances(m["session"])
        return [{"start_ms": u["start_ms"], "end_ms": u["end_ms"], "text": u["text"], "speaker": u.get("speaker")}
                for u in us]
    with open(m["hyp"], encoding="utf-8") as f:
        return [{"start_ms": 0, "end_ms": 0, "text": f.read(), "speaker": None}]


def review_items(pairs, labels, numbers, terms) -> list:
    """What a person should check by listening, per window: numbers that differ, terms missed or written where nobody
    said them, yes/no answers that flipped. All 미검증 until checked."""
    def nums(ns):
        return ", ".join(f"{n['text']} ({n['value']})" for n in ns)
    items = [{"kind": "숫자", "window": mm["window"], "ref": nums(mm["ref_only"]), "hyp": nums(mm["hyp_only"])}
             for mm in numbers["mismatches"]]
    for lab, p in zip(labels, pairs):
        for t, d in (term_stats(terms, [p])["per_term"] if terms else {}).items():
            if d["ref"] > d["recalled"]:
                items.append({"kind": "용어 누락", "window": lab, "ref": t, "hyp": ""})
            if d["inserted"]:
                items.append({"kind": "용어 삽입", "window": lab, "ref": "", "hyp": t})
        if answer_stats([p])["flips"]:
            items.append({"kind": "응답어", "window": lab, "ref": " ".join(w for w in _words(p[0]) if w in YES | NO),
                          "hyp": " ".join(w for w in _words(p[1]) if w in YES | NO)})
    return sorted(items, key=lambda it: it["window"])


def score_meeting(m) -> dict:
    ref = read_ref(m["ref"])
    hyp = hyp_rows(m)
    timed = bool(m.get("session") or m.get("hyp_rows"))
    if timed:
        pairs, labels = windows(ref, hyp), window_labels(ref, hyp)
    else:
        pairs, labels = [(" ".join(r["text"] for r in ref), hyp[0]["text"])], ["전체"]
    sc = score_text(" ".join(r["text"] for r in ref), " ".join(h["text"] for h in hyp))
    out = {"name": m["name"], "split": m["split"], **{k: m[k] for k in ("model", "mode") if m.get(k)},
           "rows": len(ref), "inaudible_marks": sum(r["inaudible"] for r in ref),
           "minutes": round((max(r["end_ms"] for r in ref) - min(r["start_ms"] for r in ref)) / 60000, 1),
           **sc, **kocer_pair(pairs), "answers": answer_stats(pairs), "numbers": number_stats(pairs, labels)}
    terms = read_terms(m["terms"]) if m.get("terms") else []
    if terms:
        out["terms"] = term_stats([t for t, _ in terms], pairs)
        out["terms_by_kind"] = term_kind_stats(terms, pairs)
    if timed and any(h.get("speaker") for h in hyp):
        from scripts.diar_eval import der, evaluate
        spk = [{"start_ms": r["start_ms"], "end_ms": r["end_ms"], "speaker": r["speaker"]} for r in ref if r["speaker"]]
        out["speakers"] = evaluate(hyp, spk)
        out["diarization"] = {**der(hyp, spk), "speaker_cer": speaker_cer([r for r in ref if r["speaker"]], hyp)}
    out["review"] = review_items(pairs, labels, out["numbers"], [t for t, _ in terms])
    return out


def system(r) -> str:
    return "/".join(r[k] for k in ("model", "mode") if r.get(k)) or "-"


def pooled(res) -> dict:
    out = {}
    for s in ("eval", "tune"):
        rs = [r for r in res if r["split"] == s]
        if rs:
            e, n = sum(r["errors"] for r in rs), sum(r["ref_chars"] for r in rs)
            out[s] = {"meetings": len(rs), "cer": round(100.0 * e / max(n, 1), 2)}
    return out


def _f(v):
    return "-" if v is None else str(v)


def _table_row(r) -> list:
    a, nu, d = r["answers"], r["numbers"], r.get("diarization") or {}
    kinds = " · ".join(f"{k} {_f(v['recall_pct'])}" for k, v in r.get("terms_by_kind", {}).items()) or "-"
    return [system(r), _f(r["cer"]), _f(r["kocer"]), _f(r["kocer_fillers"]),
            f"{a['yes']['hyp_matched']}/{a['yes']['ref']}", f"{a['no']['hyp_matched']}/{a['no']['ref']}",
            str(a["flips"]), f"{_f(nu['recall_pct'])} ({nu['matched']}/{nu['ref']})",
            f"{_f(nu['precision_pct'])} ({nu['matched']}/{nu['hyp']})",
            kinds, _f(r["terms"]["unspoken_inserted"]) if "terms" in r else "-", _f(d.get("der_pct")),
            _f(d["speaker_cer"]["speaker_cer"]) if d else "-", _f(d.get("unknown_label_pct"))]


HEAD = ["모델/방식", "CER", "kocer", "kocer_fillers", "네 재현", "아니요 재현", "뒤집힘", "숫자 재현", "숫자 정밀",
        "용어 재현(종류별)", "잘못 적힌 용어", "DER", "화자 CER", "미확인 %"]


def pooled_md(res) -> list:
    """CER pooled per model/mode and split, with a warning when the systems were scored on different meetings."""
    rs = [r for r in res if r.get("model")]
    sets = {s: sorted({r["name"] for r in rs if system(r) == s}) for s in dict.fromkeys(system(r) for r in rs)}
    if not sets:
        return []
    out = ["## 합산 (모델/방식, 분할별 CER)", "", "| 모델/방식 | 분할 | 회의 수 | CER |", "|---|---|---|---|"]
    for s in sets:
        for sp, v in pooled([r for r in rs if system(r) == s]).items():
            out.append(f"| {s} | {sp} | {v['meetings']} | {v['cer']} |")
    if len({tuple(v) for v in sets.values()}) > 1:
        out += ["", "주의: 모델/방식마다 채점한 회의 집합이 다릅니다. 합산 CER을 서로 비교하지 않는다: "
                + "; ".join(f"{s} = {', '.join(v)}" for s, v in sets.items())]
    return out + [""]


def report_md(res) -> str:
    """Per meeting: one row per model/mode, the overlap part of the speaker scores, and the 검토 필요 list."""
    out = ["# 회의 평가 보고서", "",
           "자동 점수다. `검토 필요` 항목은 사람이 녹음을 듣고 확인하기 전까지 미검증이다 (review.tsv의 `사람_판정`).",
           "숫자 재현/정밀: 회의 전체에서 정답 숫자 중 인식에 같은 값이 있는 비율 / 인식 숫자 중 정답에 있는 비율 "
           "(창별 불일치는 검토용 힌트). DER은 250 ms collar, 겹침 구간은 표 아래 줄에 따로. "
           "정답 전사의 시간 오차(±0.5초)도 DER을 올린다.", ""]
    out += pooled_md(res)
    for name in dict.fromkeys(r["name"] for r in res):
        rs = [r for r in res if r["name"] == name]
        r0 = rs[0]
        out += [f"## {name}", "",
                f"{r0['split']} · {r0['minutes']}분 · 정답 {r0['rows']}행 · [불명] {r0['inaudible_marks']}곳", "",
                "| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
        out += ["| " + " | ".join(_table_row(r)) + " |" for r in rs] + [""]
        for r in rs:
            d = r.get("diarization")
            if d:
                o = d["overlap"]
                out.append(f"- {system(r)} 겹침 {o['region_s']}초 (화자 시간 {o['ref_speech_s']}초): 놓침 {o['missed_s']}초, "
                           f"혼동 {o['confusion_s']}초 · 화자 대응 "
                           + (", ".join(f"{h}→{s}" for h, s in d["mapping"].items()) or "없음"))
        items = [(system(r), it) for r in rs for it in r.get("review", [])]
        out += ["", "### 검토 필요 (미검증)", ""]
        out += [f"- [미검증] {s} {it['window']} {it['kind']}: 정답 `{it['ref'] or '-'}` / 인식 `{it['hyp'] or '-'}`"
                for s, it in items[:REVIEW_SHOWN]] or ["- 없음"]
        if len(items) > REVIEW_SHOWN:
            out.append(f"- 외 {len(items) - REVIEW_SHOWN}건은 review.tsv")
        out.append("")
    return "\n".join(out)


def review_rows(res) -> list:
    return [{"meeting": r["name"], "system": system(r), **{k: it[k] for k in ("window", "kind", "ref", "hyp")},
             "사람_판정": "", "메모": ""} for r in res for it in r.get("review", [])]


# ---- check: transcript / term file format, before scoring

def check_ref(path) -> list:
    """Format problems of a transcript .tsv: [(line, "오류" | "경고", message)] by line. 오류 = the scores would be wrong."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    if not rows:
        return [(1, "오류", "빈 파일입니다")]
    head = [h.strip() for h in rows[0]]
    miss = [c for c in REF_COLS if c not in head]
    if miss:
        return [(1, "오류", f"열이 없습니다: {', '.join(miss)} (머리글: speaker start_s end_s text note, 탭 구분)")]
    probs, good = [], []
    if not any(any(c.strip() for c in row) for row in rows[1:]):
        return [(1, "오류", "전사 행이 없습니다")]
    if "note" not in head:
        probs.append((1, "경고", "note 열이 없습니다: 겹침을 표시할 수 없습니다"))
    for ln, row in enumerate(rows[1:], 2):
        if not any(c.strip() for c in row):
            continue
        get = dict(zip(head, (c.strip() for c in row))).get
        if len(row) > len(head):
            probs.append((ln, "오류", f"칸이 {len(row)}개입니다 (머리글은 {len(head)}개): text 안의 탭을 지웁니다"))
        try:
            a, b = float(get("start_s") or "x"), float(get("end_s") or "x")
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError
        except ValueError:
            probs.append((ln, "오류", "start_s / end_s가 숫자(초)가 아닙니다"))
            a = b = None
        if a is not None and max(a, b) > MAX_S:
            probs.append((ln, "오류", f"시간이 6시간을 넘습니다 ({a}, {b}): 밀리초가 아니라 초로 적습니다"))
            a = b = None
        if a is not None and (a < 0 or b < a):
            probs.append((ln, "오류", f"시간이 거꾸로이거나 음수입니다: start_s {a}, end_s {b}"))
        elif a is not None and b == a:
            probs.append((ln, "경고", "길이가 0초입니다"))
        if not get("text"):
            probs.append((ln, "오류", f"text가 비어 있습니다 (알아들을 수 없으면 {INAUDIBLE})"))
        sp = get("speaker") or ""
        if not sp:
            probs.append((ln, "오류", "speaker가 비어 있습니다"))
        elif not SPEAKER_RE.match(sp):
            probs.append((ln, "경고", f"speaker {sp!r}: 이름 대신 A, B, C 같은 글자로 적습니다"))
        if a is not None and 0 <= a <= b:
            good.append((ln, a, b, sp, bool(OVERLAP_MARK.search(get("note") or ""))))
    good.sort(key=lambda g: g[1])
    for i, (ln, a, b, sp, marked) in enumerate(good):
        for ln2, a2, b2, sp2, marked2 in good[:i]:
            ov = min(b, b2) - max(a, a2)
            if ov * 1000 <= OVERLAP_TOL_MS:
                continue
            if sp == sp2:
                probs.append((ln, "경고", f"{ln2}행과 같은 화자의 행이 {ov:.1f}초 겹칩니다"))
            elif not (marked or marked2):
                probs.append((ln, "오류", f"{ln2}행과 {ov:.1f}초 겹치는데 note에 겹침이 없습니다"))
    return sorted(probs, key=lambda p: p[0])


def check_terms(path) -> list:
    """Format problems of a term file (term<TAB>kind): [(line, level, message)]."""
    probs, seen = [], {}
    with open(path, encoding="utf-8-sig") as f:
        for ln, line in enumerate(f, 1):
            cols = [c.strip() for c in line.rstrip("\r\n").split("\t")]
            if not any(cols) or line.startswith("#") or cols[:2] == ["term", "kind"]:
                continue
            if len(cols) > 2:
                probs.append((ln, "오류", f"칸이 {len(cols)}개입니다: term, kind 두 칸만 씁니다"))
                continue
            term, kind = cols[0], (cols[1] if len(cols) > 1 else "") or "term"
            if not term:
                probs.append((ln, "오류", "용어가 비어 있습니다"))
                continue
            if kind not in KINDS:
                probs.append((ln, "오류", f"알 수 없는 kind {kind!r}: {' | '.join(KINDS)} 중 하나"))
            if term in seen and seen[term][1] != kind:
                probs.append((ln, "오류", f"{seen[term][0]}행에서 kind {seen[term][1]!r}였던 용어입니다: 한 가지로 씁니다"))
            elif term in seen:
                probs.append((ln, "경고", f"{seen[term][0]}행과 같은 용어입니다"))
            seen.setdefault(term, (ln, kind))
    return probs


def check_main(args) -> int:
    """`check REF.tsv [TERMS.tsv]`: prints the problems; 1 when there is an 오류."""
    ap = argparse.ArgumentParser(prog="meeting_eval.py check")
    ap.add_argument("ref")
    ap.add_argument("terms", nargs="?")
    a = ap.parse_args(args)
    probs = [(a.ref, *p) for p in check_ref(a.ref)] + ([(a.terms, *p) for p in check_terms(a.terms)] if a.terms else [])
    for path, ln, level, msg in probs:
        print(f"{path}:{ln}: {level}: {msg}")
    ne = sum(1 for p in probs if p[2] == "오류")
    print(f"오류 {ne}건, 경고 {len(probs) - ne}건" + (": 오류를 고친 뒤 점수를 냅니다" if ne else "") if probs else "문제 없음")
    return 1 if ne else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "check":
        sys.exit(check_main(argv[1:]))
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", nargs="+")
    ap.add_argument("out")
    a = ap.parse_args(argv)
    if os.path.exists(os.path.join(a.out, "meeting_eval.json")):
        sys.exit(f"{a.out}에 이전 결과(meeting_eval.json)가 있습니다. 덮어쓰지 않으니 새 폴더를 지정하세요.")
    ms = []
    for p in a.manifest:
        with open(p, encoding="utf-8") as f:
            ms += json.load(f)
    bad = [f"{m.get('name')}: {m.get('split')!r}" for m in ms if m.get("split") not in ("eval", "tune")]
    if bad:
        sys.exit("split은 eval 또는 tune이어야 합니다: " + ", ".join(bad))
    os.makedirs(a.out, exist_ok=True)
    res = [score_meeting(m) for m in ms]
    split = pooled([r for r in res if not r.get("model")])
    by_system = {s: pooled([r for r in res if r.get("model") and system(r) == s])
                 for s in dict.fromkeys(system(r) for r in res if r.get("model"))}
    with open(os.path.join(a.out, "meeting_eval.json"), "w", encoding="utf-8") as f:
        json.dump({"meetings": res, "by_split": split, **({"by_system": by_system} if by_system else {})}, f,
                  ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(report_md(res))
    rows = review_rows(res)
    with open(os.path.join(a.out, "review.tsv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["meeting", "system", "window", "kind", "ref", "hyp", "사람_판정", "메모"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({"meetings": [{k: r[k] for k in ("name", "split", "model", "mode", "cer", "kocer", "kocer_fillers")
                                    if k in r} for r in res], "by_split": split,
                      **({"by_system": by_system} if by_system else {})}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
