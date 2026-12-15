"""Why are words missing from a live meeting transcript? Classify its deletions against human subtitles, and the CER
if each class were recovered.

  envs/gateway/bin/python scripts/missing_analysis.py OUT_DIR CONFIG.json

CONFIG.json: [{"name", "vtt", "from_s", "to_s", "session", "wav", "diar_probs", "pyannote", "alts": {name: txt}}]
  session     a meeting session (results/sessions) of the clip, ideally one whose finals carry word timestamps
  diar_probs  scripts/diar_probs.py output (every speaker's probability per 80 ms frame)
  pyannote    pyannote segments of the clip (independent overlap check), alts: other transcripts of the clip
Writes OUT_DIR/report.json, report.md, runs.csv (one row per deletion run with every flag) and listen/ (clips and a
sheet for checking by ear).

Method
  The reference (subtitle cues) and the hypothesis (the session's finals in time order) are normalised as in
  scripts/sub_cer.py (common/textnorm, spaces removed) and aligned character by character with a Levenshtein
  alignment (the same edit distance as the CER). Consecutive deleted reference characters form a deletion run. A run
  is a missing utterance ("누락 발화") when it covers at least one whole reference word, otherwise a partial deletion.
  A run is timed by its neighbours in the alignment: the end of the hypothesis character before it and the start of
  the one after it (word timestamps of the finals); when that disagrees with the subtitle cue's time by > 5 s the
  cue's time is used. Each run gets every flag that applies, then one class by priority (cheaper causes first, so the
  overlap class A is not credited with misses a cheaper fix explains):
    F  subtitle vs audio: bracketed subtitle text, a caption repeated by the subtitles, or nobody speaking in the window
    C  removed before ASR: the window is mostly outside every live utterance, or inside one the gate dropped
    D  within 1 s of a 15 s forced cut
    A  two speakers at once: >= min_ms of frames with the top speaker >= p1 and the second >= p2 (default 0.5/0.5/160)
    B  short (<= 6 chars, whole words) and a backchannel word or a speaker change within 0.4 s
    E  inside a live utterance, one speaker, voice present, and spoken by evidence: another transcript of the clip has
       it, or the window is long enough for it (>= 60 ms per char)
    G  none of the above (voice present, but no evidence it was said there: unknown)
"""
import csv
import json
import os
import random
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.textnorm import edit_distance, normalize  # noqa: E402
from scripts.sub_cer import parse_subs  # noqa: E402

FRAME_MS = 80
CLASSES = "FCDABEG"
NAMES = {"F": "자막·음성 불일치", "C": "VAD/게이트 제거", "D": "15초 강제 분할 인근", "A": "두 화자 동시 발화",
         "B": "짧은 맞장구·빠른 화자 전환", "E": "단일 화자 ASR 누락", "G": "원인 불명"}
BACKCHANNEL = {"네", "예", "응", "어", "아", "음", "오", "와", "흠", "헐", "엥", "우와", "아하", "그래", "그렇죠", "그렇지",
               "그쵸", "맞아", "맞아요", "맞습니다", "그럼", "그럼요", "아니", "아니요", "진짜", "대박", "그러니까", "그니까",
               "하하", "허허", "히히", "호호", "웃음", "좋아", "좋죠", "좋아요", "알겠습니다", "네네", "예예", "응응", "어어"}
A_DEFAULT = (0.5, 0.5, 160)
A_GRID = [(0.5, p2, m) for p2 in (0.3, 0.4, 0.5, 0.65) for m in (80, 160, 320)] + [(0.65, 0.5, 160)]


# ---------------------------------------------------------------- alignment

def align(a: str, b: str) -> list:
    """Levenshtein alignment of reference a and hypothesis b: [(op, i, j)] with op in eq/sub/del/ins, i/j the index of
    the a/b character (None for the side an op does not consume). Ties prefer eq/sub, then del, then ins."""
    n, m = len(a), len(b)
    A = np.frombuffer(a.encode("utf-32-le"), np.uint32) if n else np.zeros(0, np.uint32)
    B = np.frombuffer(b.encode("utf-32-le"), np.uint32) if m else np.zeros(0, np.uint32)
    D = np.zeros((n + 1, m + 1), np.int32)
    D[0] = np.arange(m + 1)
    ar = np.arange(m + 1)
    for i in range(1, n + 1):
        t = np.empty(m + 1, np.int64)
        t[0] = i
        if m:
            t[1:] = np.minimum(D[i - 1, :-1] + (B != A[i - 1]), D[i - 1, 1:] + 1)
        D[i] = np.minimum.accumulate(t - ar) + ar
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            ops.append(("eq" if a[i - 1] == b[j - 1] else "sub", i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            ops.append(("del", i - 1, None)); i -= 1
        else:
            ops.append(("ins", None, j - 1)); j -= 1
    return ops[::-1]


def deletion_runs(ops) -> list:
    """Consecutive deleted reference characters: [{"i0", "i1" (inclusive), "j" (hypothesis index after the run)}]."""
    runs, j = [], 0
    for op, i, jj in ops:
        if op == "del":
            if runs and runs[-1]["i1"] == i - 1 and runs[-1]["open"]:
                runs[-1]["i1"] = i
            else:
                runs.append({"i0": i, "i1": i, "j": j, "open": True})
        else:
            if runs:
                runs[-1]["open"] = False
            if jj is not None:
                j = jj + 1
    for r in runs:
        r.pop("open")
    return runs


# ---------------------------------------------------------------- inputs

def reference(cues) -> dict:
    """Characters of the normalised cues with their cue, word, time (interpolated in the cue) and bracket flag."""
    ch, cue, word, t, br = [], [], [], [], []
    w = 0
    for ci, c in enumerate(cues):
        raw = c["text"]
        flat = normalize(raw).replace(" ", "")
        mark = [False] * len(flat)
        for m in re.finditer(r"[(\[（【<]([^)\]）】>]*)[)\]）】>]", raw):
            inner = normalize(m.group(1)).replace(" ", "")
            k = flat.find(inner) if inner else -1
            if k >= 0:
                mark[k:k + len(inner)] = [True] * len(inner)
        pos = 0
        for tok in normalize(raw).split():
            for x in tok:
                frac = (pos + 0.5) / max(1, len(flat))
                ch.append(x); cue.append(ci); word.append(w)
                t.append(1000 * (c["start_s"] + frac * (c["end_s"] - c["start_s"])))
                br.append(mark[pos])
                pos += 1
            w += 1
    return {"text": "".join(ch), "cue": cue, "word": word, "t": t, "bracket": br}


def hypothesis(finals) -> dict:
    """Characters of the kept finals (time order) with their final index and time from the word timestamps (spread
    over the utterance when a final has none)."""
    ch, fi, t0, t1 = [], [], [], []
    for k, f in enumerate(finals):
        toks = f["text"].split()
        words = f.get("words") if isinstance(f.get("words"), list) and [w[0] for w in f["words"]] == toks else None
        spans = []
        if words:
            for w in words:
                spans.append((f["start_ms"] + w[1], f["start_ms"] + w[2]) if w[1] is not None else None)
            for x in range(len(spans)):                        # untimed token: between its neighbours
                if spans[x] is None:
                    prev = next((spans[y][1] for y in range(x - 1, -1, -1) if spans[y]), f["start_ms"])
                    nxt = next((spans[y][0] for y in range(x + 1, len(spans)) if spans[y]), f["end_ms"])
                    spans[x] = (prev, max(prev, nxt))
        else:
            n = [len(normalize(x).replace(" ", "")) for x in toks]
            tot, acc = max(1, sum(n)), 0
            for c in n:
                a = f["start_ms"] + (f["end_ms"] - f["start_ms"]) * acc / tot
                acc += c
                spans.append((a, f["start_ms"] + (f["end_ms"] - f["start_ms"]) * acc / tot))
        for tok, (a, b) in zip(toks, spans):
            cs = normalize(tok).replace(" ", "")
            for q, x in enumerate(cs):
                ch.append(x); fi.append(k)
                t0.append(a + (b - a) * q / len(cs)); t1.append(a + (b - a) * (q + 1) / len(cs))
    return {"text": "".join(ch), "final": fi, "t0": t0, "t1": t1}


def session_finals(sid: str) -> list:
    from server.mvp.store import SessionStore
    lines = SessionStore(os.path.join(ROOT, "results", "sessions"))._lines(sid)
    return sorted((o for o in lines if o.get("type") == "final"), key=lambda o: o["start_ms"])


def matched(ops, n) -> np.ndarray:
    """Per reference character: did the hypothesis have it (eq)?"""
    out = np.zeros(n, bool)
    for op, i, _ in ops:
        if op == "eq":
            out[i] = True
    return out


# ---------------------------------------------------------------- flags

def overlap_frames(P, p1, p2) -> np.ndarray:
    s = np.sort(P, 1)[:, ::-1]
    return (s[:, 0] >= p1) & (s[:, 1] >= p2)


def frames(a_ms, b_ms, n):
    return max(0, int(a_ms // FRAME_MS)), min(n, int(-(-b_ms // FRAME_MS)))


def classify(fl: dict) -> str:
    if fl["F_bracket"] or fl["F_dup"] or fl["F_nospeech"]:
        return "F"
    if fl["C_gap"] or fl["C_dropped"]:
        return "C"
    if fl["D_cut"]:
        return "D"
    if fl["A"]:
        return "A"
    if fl["B"]:
        return "B"
    if fl["E"]:
        return "E"
    return "G"


def analyse(cfg) -> dict:
    with open(cfg["vtt"], encoding="utf-8-sig") as f:
        cues = parse_subs(f.read(), cfg["from_s"], cfg["to_s"])
    for c in cues:
        c["start_s"] -= cfg["from_s"]; c["end_s"] -= cfg["from_s"]
    allf = session_finals(cfg["session"])
    kept = [f for f in allf if (f.get("text") or "").strip()]
    dropped = [f for f in allf if f.get("dropped") or (not (f.get("text") or "").strip() and f.get("raw_text"))]
    R, H = reference(cues), hypothesis(kept)
    ops = align(R["text"], H["text"])
    n_err = sum(op != "eq" for op, _, _ in ops)
    official_ref = normalize(" ".join(c["text"] for c in cues)).replace(" ", "")
    official_hyp = normalize(" ".join(f["text"] for f in kept)).replace(" ", "")
    official = edit_distance(official_hyp, official_ref)
    counts = {k: sum(op == k for op, _, _ in ops) for k in ("sub", "del", "ins")}
    P = np.load(cfg["diar_probs"])
    nF = len(P)
    top = np.argmax(P, 1)
    voiced = P.max(1) >= 0.5
    ov = {g: overlap_frames(P, g[0], g[1]) for g in A_GRID}
    spans = [(f["start_ms"], f["end_ms"]) for f in kept]
    dspans = [(f["start_ms"], f["end_ms"]) for f in dropped]
    cuts = [f["end_ms"] for f in allf if f["end_ms"] - f["start_ms"] >= 14900]
    alt_has = {}
    for name, path in (cfg.get("alts") or {}).items():
        with open(path, encoding="utf-8") as fh:
            alt = normalize(fh.read()).replace(" ", "")
        alt_has[name] = matched(align(R["text"], alt), len(R["text"]))
    whole = {}
    for i, w in enumerate(R["word"]):
        whole.setdefault(w, []).append(i)

    runs = deletion_runs(ops)
    deleted = np.zeros(len(R["text"]), bool)
    for r in runs:
        deleted[r["i0"]:r["i1"] + 1] = True
    full_words = {w for w, idx in whole.items() if deleted[idx].all()}
    out = []
    for r in runs:
        i0, i1, j = r["i0"], r["i1"], r["j"]
        txt = R["text"][i0:i1 + 1]
        nch = len(txt)
        cue_a, cue_b = R["t"][i0], R["t"][i1]
        ta = H["t1"][j - 1] if j > 0 else cue_a
        tb = H["t0"][j] if j < len(H["text"]) else cue_b
        ta, tb = min(ta, tb), max(ta, tb)
        timing = "words"
        if abs((ta + tb) / 2 - (cue_a + cue_b) / 2) > 5000:
            ta, tb, timing = min(cue_a, cue_b) - 300, max(cue_a, cue_b) + 300, "cue"
        width = tb - ta
        c = (ta + tb) / 2
        wa, wb = (c - 120, c + 120) if width < 240 else (ta, tb)
        fa, fb = frames(wa - FRAME_MS, wb + FRAME_MS, nF)
        win = slice(fa, fb)

        def covered(sp):
            got = sum(max(0, min(b, wb) - max(a, wa)) for a, b in sp)
            return got / max(1.0, wb - wa)
        wset = set(R["word"][i0:i1 + 1])
        whole_word = bool(wset & full_words)
        vfrac = float(voiced[win].mean()) if fb > fa else 0.0
        ta_t, tb_t = frames(wa - 400, wb + 400, nF)
        tops = top[ta_t:tb_t][voiced[ta_t:tb_t]]
        turn = len({int(s) for s in set(tops.tolist()) if (tops == s).sum() >= 2}) >= 2
        backch = whole_word and (txt in BACKCHANNEL or any(txt == x * k for x in BACKCHANNEL for k in (2, 3)))
        prev = R["text"][max(0, i0 - nch):i0]
        alts = {k: float(v[i0:i1 + 1].mean()) >= 0.5 for k, v in alt_has.items()}
        fl = {"F_bracket": all(R["bracket"][i0:i1 + 1]),
              "F_dup": nch >= 3 and prev == txt,
              "F_nospeech": width >= 240 and vfrac < 0.2,
              "C_gap": covered(spans) < 0.5 and covered(dspans) < 0.5,
              "C_dropped": covered(dspans) >= 0.5,
              "D_cut": any(wa - 1000 <= x <= wb + 1000 for x in cuts),
              "B": whole_word and nch <= 6 and (backch or turn),
              "B_backchannel": backch, "B_turn": turn,
              **{f"alt_{k}": v for k, v in alts.items()}}
        for g in A_GRID:
            fl[f"A@{g[0]}/{g[1]}/{g[2]}"] = int(ov[g][win].sum()) * FRAME_MS >= g[2]
        fl["A"] = fl["A@%s/%s/%s" % A_DEFAULT]
        roomy = width >= 60 * nch
        fl["E_base"] = covered(spans) >= 0.5 and vfrac >= 0.3 and (any(alts.values()) or roomy)
        fl["E"] = fl["E_base"] and not fl["A"]
        fl["roomy"] = roomy
        out.append({"i0": i0, "i1": i1, "text": txt, "chars": nch, "whole_word": whole_word,
                    "t0_ms": round(ta), "t1_ms": round(tb), "timing": timing, "voiced_frac": round(vfrac, 2),
                    "ref_context": R["text"][max(0, i0 - 12):i0] + "[" + txt + "]" + R["text"][i1 + 1:i1 + 13],
                    "hyp_context": H["text"][max(0, j - 12):j] + "|" + H["text"][j:j + 12],
                    "flags": fl, "cls": classify(fl)})
    # control: the same overlap test on windows of the same widths centred on characters the hypothesis got right.
    # If overlap had nothing to do with missing words, deleted characters would be flagged at this rate.
    rng = random.Random(11)
    centres = [(H["t0"][j] + H["t1"][j]) / 2 for op, _, j in ops if op == "eq"]
    expect = {g: 0.0 for g in A_GRID}
    for r in out:
        w = max(240, r["t1_ms"] - r["t0_ms"])
        for _ in range(20):
            c = rng.choice(centres)
            fa, fb = frames(c - w / 2 - FRAME_MS, c + w / 2 + FRAME_MS, nF)
            for g in A_GRID:
                expect[g] += r["chars"] * (int(ov[g][fa:fb].sum()) * FRAME_MS >= g[2]) / 20
    dch = max(1, sum(r["chars"] for r in out))
    control = {f"A@{g[0]}/{g[1]}/{g[2]}": round(100 * expect[g] / dch, 1) for g in A_GRID}
    return {"name": cfg["name"], "ref_chars": len(R["text"]), "errors": n_err, "official_errors": official,
            "control_a_pct": control,
            "official_ref_chars": len(official_ref), "ops": counts, "runs": out, "probs": P, "ov": ov, "cues": cues,
            "pyannote": cfg.get("pyannote"), "wav": cfg.get("wav"), "R": R, "H": H, "ops_list": ops}


# ---------------------------------------------------------------- reports

def summarise(res) -> dict:
    N, E = res["ref_chars"], res["errors"]
    by = {c: {"chars": 0, "utterances": 0, "partial_runs": 0} for c in CLASSES}
    for r in res["runs"]:
        b = by[r["cls"]]
        b["chars"] += r["chars"]
        b["utterances" if r["whole_word"] else "partial_runs"] += 1
    D = res["ops"]["del"]
    rec = {c: {str(p): round(100 * (E - p / 100 * by[c]["chars"]) / N, 2) for p in (25, 50, 75, 100)} for c in CLASSES}
    multi = {}
    for r in res["runs"]:
        fl = r["flags"]
        tags = [c for c, on in (("F", fl["F_bracket"] or fl["F_dup"] or fl["F_nospeech"]), ("C", fl["C_gap"] or fl["C_dropped"]),
                                ("D", fl["D_cut"]), ("A", fl["A"]), ("B", fl["B"]), ("E", fl["E"])) if on]
        if len(tags) >= 2:
            k = "+".join(tags)
            multi[k] = multi.get(k, 0) + r["chars"]
    grid = {}
    for g in A_GRID:
        key = f"A@{g[0]}/{g[1]}/{g[2]}"
        prim = 0
        for r in res["runs"]:
            fl = dict(r["flags"]); fl["A"] = fl[key]
            fl["E"] = fl["E_base"] and not fl[key]
            if classify(fl) == "A":
                prim += r["chars"]
        flagged = sum(r["chars"] for r in res["runs"] if r["flags"][key])
        excess = max(0, round(flagged - D * res["control_a_pct"][key] / 100))
        grid[key] = {"frames_pct": round(100 * float(res["ov"][g].mean()), 1), "chars_flagged": flagged,
                     "flagged_pct_of_deleted": round(100 * flagged / max(1, D), 1),
                     "flagged_pct_of_correct_chars": res["control_a_pct"][key],
                     "chars_excess_over_control": excess,
                     "cer_if_excess_recovered": round(100 * (E - excess) / N, 2),
                     "chars_primary": prim, "cer_if_all_recovered": round(100 * (E - prim) / N, 2)}
    return {"ref_chars": N, "errors": E, "cer": round(100 * E / N, 2), "official_errors": res["official_errors"],
            "official_ref_chars": res["official_ref_chars"], "sub": res["ops"]["sub"], "del": D, "ins": res["ops"]["ins"],
            "del_runs": len(res["runs"]), "missing_utterances": sum(r["whole_word"] for r in res["runs"]),
            "by_class": by, "cer_if_recovered": rec, "multi_flag_chars": dict(sorted(multi.items(), key=lambda x: -x[1])),
            "alt_evidence_chars": {k: sum(r["chars"] for r in res["runs"] if r["flags"].get(k))
                                   for k in res["runs"][0]["flags"] if k.startswith("alt_")} if res["runs"] else {},
            "a_threshold_grid": grid}


def pyannote_check(res) -> dict:
    """Agreement of the diarization model's overlap frames with pyannote's (segments of >= 2 speakers at once), and the
    overlap rate inside subtitle cues that hold two speakers ("- " lines) vs the other cues."""
    P, n = res["probs"], len(res["probs"])
    out = {}
    if res["pyannote"] and os.path.exists(res["pyannote"]):
        cnt = np.zeros(n, int)
        for s in json.load(open(res["pyannote"])):
            a, b = frames(s["start_ms"], s["end_ms"], n)
            cnt[a:b] += 1
        py = cnt >= 2
        out["pyannote_overlap_pct"] = round(100 * float(py.mean()), 1)
        for g, m in res["ov"].items():
            k = f"A@{g[0]}/{g[1]}/{g[2]}"
            tp = int((m & py).sum())
            out[k] = {"precision_vs_pyannote": round(tp / max(1, m.sum()), 3), "recall_vs_pyannote": round(tp / max(1, py.sum()), 3)}
    dia, sing = np.zeros(n, bool), np.zeros(n, bool)
    for c in res["cues"]:
        a, b = frames(1000 * c["start_s"], 1000 * c["end_s"], n)
        t = c["text"].strip()
        (dia if t.startswith("-") and " - " in t else sing)[a:b] = True
    sing &= ~dia
    m = res["ov"][A_DEFAULT]
    out["overlap_pct_in_dialogue_cues"] = round(100 * float(m[dia].mean()), 1) if dia.any() else None
    out["overlap_pct_in_single_cues"] = round(100 * float(m[sing].mean()), 1) if sing.any() else None
    return out


def listen_pack(res, out_dir, rng, per_kind=5, per_class=3) -> list:
    import soundfile as sf
    if not res["wav"]:
        return []
    audio, sr = sf.read(res["wav"], dtype="float32")
    d = os.path.join(out_dir, "listen")
    os.makedirs(d, exist_ok=True)
    rows = []
    m = res["ov"][A_DEFAULT]
    P = res["probs"]
    voiced = P.max(1) >= 0.5

    def regions(mask, min_frames):
        out, i = [], 0
        while i < len(mask):
            if mask[i]:
                k = i
                while k < len(mask) and mask[k]:
                    k += 1
                if k - i >= min_frames:
                    out.append((i, k))
                i = k
            else:
                i += 1
        return out

    def clip(kind, a_ms, b_ms, verdict, detail):
        a_ms, b_ms = max(0, a_ms), min(1000 * len(audio) / sr, b_ms)
        name = f"{res['name']}_{kind}_{int(a_ms)}.wav"
        sf.write(os.path.join(d, name), audio[int(a_ms * sr / 1000):int(b_ms * sr / 1000)], sr)
        rows.append({"file": name, "video": res["name"], "start_s": round(a_ms / 1000, 2), "end_s": round(b_ms / 1000, 2),
                     "kind": kind, "model_verdict": verdict, "detail": detail, "사람_판정": "", "메모": ""})

    ovr = regions(m, 4)
    for a, b in rng.sample(ovr, min(per_kind, len(ovr))):
        s = np.argsort(P[a:b].mean(0))[::-1][:2]
        clip("overlap", a * FRAME_MS - 500, b * FRAME_MS + 500, "두 명 동시 (모델)",
             f"겹침 {(b - a) * FRAME_MS} ms, 화자 S{s[0] + 1}+S{s[1] + 1}")
    single = regions(voiced & ~m, 25)
    for a, b in rng.sample(single, min(per_kind, len(single))):
        c = (a + b) // 2
        clip("single", c * FRAME_MS - 1000, c * FRAME_MS + 1000, "한 명 (모델)", f"화자 S{int(np.argmax(P[c])) + 1}")
    for cl in CLASSES:
        rs = [r for r in res["runs"] if r["cls"] == cl and r["chars"] >= 2]
        for r in rng.sample(rs, min(per_class, len(rs))):
            clip(f"miss{cl}", r["t0_ms"] - 1000, r["t1_ms"] + 1000, f"{cl} {NAMES[cl]}",
                 f"빠진 말 [{r['text']}] 자막 {r['ref_context']} / 인식 {r['hyp_context']}")
    return rows


def md_report(summ, checks) -> str:
    L = ["# 누락 오류 원인 분석", ""]
    names = list(summ)
    L += ["## 영상별 기본 수치", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k, lab in (("ref_chars", "정답 글자 수"), ("cer", "CER %"), ("sub", "대체"), ("del", "누락 글자"), ("ins", "삽입"),
                   ("del_runs", "누락 구간 수"), ("missing_utterances", "누락 발화 수(단어 통째)")):
        L.append(f"| {lab} | " + " | ".join(str(summ[n][k]) for n in names) + " |")
    L += ["", "## 분류별 누락 (글자 / 누락 발화 / 부분 누락 구간)", "", "| 분류 | " + " | ".join(names) + " |",
          "|---|" + "---|" * len(names)]
    for c in CLASSES:
        L.append(f"| {c} {NAMES[c]} | " + " | ".join(
            f"{summ[n]['by_class'][c]['chars']} ({100 * summ[n]['by_class'][c]['chars'] / max(1, summ[n]['del']):.0f}%) / "
            f"{summ[n]['by_class'][c]['utterances']} / {summ[n]['by_class'][c]['partial_runs']}" for n in names) + " |")
    L += ["", "## 복구 시 예상 CER (%)", ""]
    for n in names:
        L += [f"### {n} (현재 {summ[n]['cer']})", "", "| 분류 | 25% | 50% | 75% | 100% |", "|---|---|---|---|---|"]
        for c in CLASSES:
            r = summ[n]["cer_if_recovered"][c]
            L.append(f"| {c} | {r['25']} | {r['50']} | {r['75']} | {r['100']} |")
        L.append("")
    L += ["## 겹침 기준별 (1위 확률/2위 확률/최소 길이)", ""]
    for n in names:
        L += [f"### {n}", "", "| 기준 | 겹침 프레임 % | 누락 글자 중 겹침 % | 대조 % (정상 위치, 같은 폭) | 대조 초과 글자 | "
              "초과분 100% 복구 시 CER | A 우선 분류 글자 | A 100% 복구 시 CER | pyannote 대비 정밀도 | 재현율 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k, g in summ[n]["a_threshold_grid"].items():
            pc = checks[n].get(k, {})
            L.append(f"| {k[2:]} | {g['frames_pct']} | {g.get('flagged_pct_of_deleted', '-')} | "
                     f"{g.get('flagged_pct_of_correct_chars', '-')} | {g.get('chars_excess_over_control', '-')} | "
                     f"{g.get('cer_if_excess_recovered', '-')} | {g['chars_primary']} | {g['cer_if_all_recovered']} | "
                     f"{pc.get('precision_vs_pyannote', '-')} | {pc.get('recall_vs_pyannote', '-')} |")
        L.append("")
    L += ["## 중복 플래그 (글자 수)", ""]
    for n in names:
        L.append(f"- {n}: " + ", ".join(f"{k} {v}" for k, v in summ[n]["multi_flag_chars"].items()))
    return "\n".join(L) + "\n"


def pooled(summ) -> dict:
    tot = {"ref_chars": 0, "errors": 0, "sub": 0, "del": 0, "ins": 0, "del_runs": 0, "missing_utterances": 0,
           "official_errors": 0, "official_ref_chars": 0}
    by = {c: {"chars": 0, "utterances": 0, "partial_runs": 0} for c in CLASSES}
    for s in summ.values():
        for k in tot:
            tot[k] += s[k]
        for c in CLASSES:
            for k in by[c]:
                by[c][k] += s["by_class"][c][k]
    N, E = tot["ref_chars"], tot["errors"]
    tot["cer"] = round(100 * E / N, 2)
    tot["by_class"] = by
    tot["cer_if_recovered"] = {c: {str(p): round(100 * (E - p / 100 * by[c]["chars"]) / N, 2) for p in (25, 50, 75, 100)}
                               for c in CLASSES}
    multi = {}
    for s in summ.values():
        for k, v in s["multi_flag_chars"].items():
            multi[k] = multi.get(k, 0) + v
    tot["multi_flag_chars"] = dict(sorted(multi.items(), key=lambda x: -x[1]))
    grid = {}
    for s in summ.values():
        for k, g in s["a_threshold_grid"].items():
            x = grid.setdefault(k, {"frames_pct": [], "chars_flagged": 0, "chars_primary": 0, "chars_excess_over_control": 0})
            x["frames_pct"].append(g["frames_pct"]); x["chars_flagged"] += g["chars_flagged"]
            x["chars_primary"] += g["chars_primary"]; x["chars_excess_over_control"] += g["chars_excess_over_control"]
    for k, x in grid.items():
        x["frames_pct"] = round(sum(x["frames_pct"]) / len(x["frames_pct"]), 1)
        x["cer_if_all_recovered"] = round(100 * (E - x["chars_primary"]) / N, 2)
        x["cer_if_excess_recovered"] = round(100 * (E - x["chars_excess_over_control"]) / N, 2)
        x["flagged_pct_of_deleted"] = round(100 * x["chars_flagged"] / max(1, tot["del"]), 1)
        x["flagged_pct_of_correct_chars"] = round(sum(s["del"] * s["a_threshold_grid"][k]["flagged_pct_of_correct_chars"]
                                                      for s in summ.values()) / max(1, tot["del"]), 1)
    tot["a_threshold_grid"] = grid
    return tot


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    out_dir, cfg_path = argv
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(7)
    summ, checks, sheet, allruns = {}, {}, [], []
    for cfg in json.load(open(cfg_path)):
        res = analyse(cfg)
        summ[cfg["name"]] = summarise(res)
        checks[cfg["name"]] = pyannote_check(res)
        sheet += listen_pack(res, out_dir, rng)
        for r in res["runs"]:
            allruns.append({"video": cfg["name"], **{k: v for k, v in r.items() if k != "flags"}, **r["flags"]})
        print(json.dumps({"video": cfg["name"], "cer": summ[cfg["name"]]["cer"], "errors": res["errors"],
                          "official_errors": res["official_errors"], "ref_chars": res["ref_chars"],
                          "official_ref_chars": res["official_ref_chars"]}, ensure_ascii=False), flush=True)
    summ["전체"] = pooled(summ)
    checks["전체"] = {}
    json.dump({"videos": summ, "overlap_checks": checks}, open(os.path.join(out_dir, "report.json"), "w"),
              ensure_ascii=False, indent=1)
    open(os.path.join(out_dir, "report.md"), "w").write(md_report(summ, checks))
    with open(os.path.join(out_dir, "runs.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(allruns[0]))
        w.writeheader(); w.writerows(allruns)
    if sheet:
        with open(os.path.join(out_dir, "listen", "sheet.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(sheet[0]))
            w.writeheader(); w.writerows(sheet)


if __name__ == "__main__":
    main(sys.argv[1:])
