"""Scoring of the separation PoC (scripts/sep_poc.py). Run with envs/analysis (numpy, kocer, kiwipiepy).

Stage 1 (deletion runs known; the subtitle picks the best output = Oracle, kept apart):
  For every class-A deletion run and padding, each transcript of the window (mix = the same window re-transcribed
  without separation; s1 / s2 = the two separated outputs) is fit-aligned into the reference around the run (the
  transcript entirely, the reference with free ends). A run character is recovered when that alignment matches it.
    mix          control: re-transcribing the mixture alone
    sep_both     s1 and s2 both kept (no selection; what adding both outputs would give)
    sep_oracle   per run the output with the most recovered characters (Oracle)
    any_oracle   per run the best of mix / s1 / s2 (Oracle)
  live_err = substituted + inserted characters of the live transcript in the same stretch (reference lo..hi, hypothesis
             within 1 s of the window), the level the candidates' counts are compared with
  kept_ok  = share of the reference characters the live transcript had right, at a live time inside the window,
             that the candidate still has (1 - kept_ok = damage if the candidate replaced the live text)
  new_err  = substituted + inserted characters of the candidate's own alignment (s1 + s2 for sep_both)
  dup      = windows where the shorter output's characters are >= 50 % found in the other output
  chance   = the same recovery with every window given another window's transcripts (shuffled_asr, 3 seeds): what the
             fit alignment matches by chance
Stage 2 (automatic; Nemotron overlap regions only, no subtitle, no deletion position):
  Every window of a condition x padding is processed. Each output's words are matched against the transcript already
  there (live text + words added so far, +-1 s around the window) by a longest-common-subsequence alignment; words
  with fewer than half of their characters matched are new and are added at their time; nothing of the live text is
  changed or removed.
    auto         both separated outputs (primary, declared before scoring: 0.5/0.5/160 @ 1000 ms)
    auto_energy  as auto, skipping an output whose raw level is 20 dB below the other one
    auto_nofill  as auto, leaving out added groups made only of backchannels / fillers (error_types.FILLERS)
    auto_mix     control: the same procedure with the mixture re-transcribed instead of separated outputs
    oracle       auto, keeping only added groups whose characters are >= 50 % matched to reference characters the live
                 transcript had deleted (subtitle used: Oracle)
    oracle_word  the same, one group per word
    oracle_word_all  one group per word and no novelty test (every output word is put in, then the subtitle keeps the
                 words that fill deletions): the closest this merge gets to a perfect selection of separated words
"""
import collections
import csv
import json
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.textnorm import normalize  # noqa: E402
from scripts.error_types import anchor_chunks, fillers_only, kocer_scores, lcs_matched, raw_words  # noqa: E402
from scripts.missing_analysis import A_DEFAULT, align, analyse, session_finals  # noqa: E402
from scripts.sub_cer import parse_subs  # noqa: E402

PRIMARY = "0.5/0.5/160@1000"


def flat(text: str) -> str:
    return normalize(text or "").replace(" ", "")


def fit_align(a: str, b: str) -> list:
    """All of b aligned to a stretch of a (a's leading / trailing characters are free). [(op, i, j)] like align()."""
    n, m = len(a), len(b)
    if not m:
        return []
    A = np.frombuffer(a.encode("utf-32-le"), np.uint32) if n else np.zeros(0, np.uint32)
    B = np.frombuffer(b.encode("utf-32-le"), np.uint32)
    D = np.zeros((n + 1, m + 1), np.int32)
    D[0] = np.arange(m + 1)
    ar = np.arange(m + 1)
    for i in range(1, n + 1):
        t = np.empty(m + 1, np.int64)
        t[0] = 0
        t[1:] = np.minimum(D[i - 1, :-1] + (B != A[i - 1]), D[i - 1, 1:] + 1)
        D[i] = np.minimum.accumulate(t - ar) + ar
    i, j, ops = int(np.argmin(D[:, m])), m, []
    while j > 0:
        if i > 0 and D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            ops.append(("eq" if a[i - 1] == b[j - 1] else "sub", i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            ops.append(("del", i - 1, None)); i -= 1
        else:
            ops.append(("ins", None, j - 1)); j -= 1
    return ops[::-1]


def found_share(short: str, long: str) -> float:
    """Share of short's characters found in order in long (LCS)."""
    if not short or not long:
        return 0.0
    return float(lcs_matched(long, short).mean())


def timed_tokens(words, text, a_ms, b_ms) -> list:
    """[(normalised token, raw token, t0, t1)] of an ASR result, absolute ms; untimed results are spread evenly."""
    toks = (text or "").split()
    spans = None
    if isinstance(words, list) and [w[0] for w in words] == toks:
        spans = [(a_ms + w[1], a_ms + w[2]) if w[1] is not None else None for w in words]
    if spans is None or any(s is None for s in spans):
        n = max(1, len(toks))
        spans = [(a_ms + (b_ms - a_ms) * k / n, a_ms + (b_ms - a_ms) * (k + 1) / n) for k in range(len(toks))]
    return [(flat(t), t, s, e) for t, (s, e) in zip(toks, spans) if flat(t)]


# ---------------------------------------------------------------- inputs

def load(out_dir, cfg_path):
    with open(os.path.join(out_dir, "plan.json")) as f:
        plan = json.load(f)
    asr = {}
    with open(os.path.join(out_dir, "asr.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            asr[r["id"]] = r
    jobs = {j["id"]: j for j in plan["jobs"]}
    with open(cfg_path) as f:
        cfgs = json.load(f)
    vids = {}
    for cfg in cfgs:
        res = analyse(cfg)
        R, H, ops = res["R"], res["H"], res["ops_list"]
        orig_ok = np.zeros(len(R["text"]), bool)
        deleted = np.zeros(len(R["text"]), bool)
        for op, i, _ in ops:
            if op == "eq":
                orig_ok[i] = True
            elif op == "del":
                deleted[i] = True
        a_del = np.zeros(len(R["text"]), bool)
        for r in res["runs"]:
            if r["cls"] == "A":
                a_del[r["i0"]:r["i1"] + 1] = True
        with open(cfg["vtt"], encoding="utf-8-sig") as f:
            cues = parse_subs(f.read(), cfg["from_s"], cfg["to_s"])
        kept = [f for f in session_finals(cfg["session"]) if (f.get("text") or "").strip()]
        vids[cfg["name"]] = {"R": R, "H": H, "ops": ops, "orig_ok": orig_ok, "deleted": deleted, "a_del": a_del,
                             "runs": res["runs"], "cues": [c["text"] for c in cues], "kept": kept,
                             "dur_ms": plan["videos"][cfg["name"]]["dur_ms"]}
    return plan, asr, jobs, vids


# ---------------------------------------------------------------- stage 1

def live_times(v) -> np.ndarray:
    """Per reference character, the start time the live transcript gave the character matched to it (nan if none)."""
    if "_lt" not in v:
        lt = np.full(len(v["R"]["text"]), np.nan)
        for op, i, j in v["ops"]:
            if op == "eq":
                lt[i] = v["H"]["t0"][j]
        v["_lt"] = lt
    return v["_lt"]


def stage1(plan, asr, jobs, vids) -> dict:
    out = {}
    for cond in plan["conds"]:
        for pad in plan["pads"]:
            rows = []
            for r in plan["stage1"]:
                if cond not in r["conds"]:
                    continue
                v = vids[r["video"]]
                R = v["R"]
                ids = r["windows"][str(pad)]
                w0, w1 = jobs[ids[0]]["a"], jobs[ids[-1]]["b"]
                t = np.asarray(R["t"])
                lt = live_times(v)
                ok_in = [int(i) for i in np.flatnonzero(v["orig_ok"] & (lt >= w0) & (lt <= w1))]
                near = np.flatnonzero((t >= w0 - 1000) & (t <= w1 + 1000))
                lo = min([r["i0"]] + ok_in[:1] + ([int(near.min())] if len(near) else []))
                hi = max([r["i1"]] + ok_in[-1:] + ([int(near.max())] if len(near) else []))
                sub = R["text"][lo:hi + 1]
                run = set(range(r["i0"], r["i1"] + 1))

                def score(text):
                    ops = fit_align(sub, flat(text))
                    eq = {i + lo for op, i, _ in ops if op == "eq"}
                    err = sum(op in ("sub", "ins") for op, _, _ in ops)
                    return eq, err
                cand = {"mix": [], "s1": [], "s2": []}
                for jid in ids:
                    a = asr[jid]
                    for k in cand:
                        cand[k].append(a[k]["text"])
                res = {}
                eqs = {}
                for k in ("mix", "s1", "s2"):
                    eqs[k], e = score(" ".join(cand[k]))
                    res[k] = {"rec": len(eqs[k] & run), "err": e}
                both = eqs["s1"] | eqs["s2"]
                res["sep_both"] = {"rec": len(both & run), "err": res["s1"]["err"] + res["s2"]["err"], "eq": both}
                best = max(("s1", "s2"), key=lambda k: (res[k]["rec"], -res[k]["err"]))
                res["sep_oracle"] = {**res[best], "eq": eqs[best]}
                anyb = max(("mix", "s1", "s2"), key=lambda k: (res[k]["rec"], -res[k]["err"]))
                res["any_oracle"] = {**res[anyb], "eq": eqs[anyb]}
                res["mix"]["eq"] = eqs["mix"]
                live_err = sum(1 for op, i, j in v["ops"] if op in ("sub", "ins") and (
                    (i is not None and lo <= i <= hi) or (i is None and j is not None and
                                                         w0 - 1000 <= v["H"]["t0"][j] <= w1 + 1000)))
                s1t, s2t = flat(" ".join(cand["s1"])), flat(" ".join(cand["s2"]))
                short, long_ = sorted((s1t, s2t), key=len)
                dup = found_share(short, long_) >= 0.5 and len(short) >= 2
                row = {"video": r["video"], "chars": r["chars"], "whole_word": r["whole_word"], "text": r["text"],
                       "t0_ms": r["t0_ms"], "dup": dup, "live_err": live_err, "ok_in": len(ok_in), "texts": cand}
                for k in ("mix", "sep_both", "sep_oracle", "any_oracle"):
                    row[k] = {"rec": res[k]["rec"], "err": res[k]["err"],
                              "kept_ok": sum(1 for i in ok_in if i in res[k]["eq"])}
                rows.append(row)
            out[f"{cond}@{pad}"] = rows
    return out


def shuffled_asr(plan, asr, cond, pad, rng) -> dict:
    """Chance control for stage 1: every window of condition cond gets the transcripts of another window of the same
    video (a random cycle, so never its own), all on its first piece. Recovery measured this way is what the fit
    alignment finds by chance."""
    out = dict(asr)
    byv = collections.defaultdict(list)
    for r in plan["stage1"]:
        if cond in r["conds"]:
            byv[r["video"]].append(r["windows"][str(pad)])
    for wins in byv.values():
        order = wins[:]
        rng.shuffle(order)
        for q, ids in enumerate(order):
            src = order[(q + 1) % len(order)]
            txt = {k: " ".join(asr[j][k]["text"] for j in src) for k in ("mix", "s1", "s2")}
            for n, j in enumerate(ids):
                out[j] = {**asr[j], **{k: {**asr[j][k], "text": txt[k] if n == 0 else ""} for k in txt}}
    return out


def summarise1(rows) -> dict:
    def agg(rs):
        n = sum(r["chars"] for r in rs)
        ok = sum(r["ok_in"] for r in rs)
        s = {"runs": len(rs), "chars": n, "missing_utterances": sum(r["whole_word"] for r in rs),
             "dup_windows_pct": round(100 * sum(r["dup"] for r in rs) / max(1, len(rs)), 1),
             "live_err": sum(r["live_err"] for r in rs)}
        for k in ("mix", "sep_both", "sep_oracle", "any_oracle"):
            rec = sum(r[k]["rec"] for r in rs)
            utt = [r for r in rs if r["whole_word"]]
            s[k] = {"rec_chars": rec, "rec_pct": round(100 * rec / max(1, n), 1),
                    "full": sum(r[k]["rec"] == r["chars"] for r in rs),
                    "partial": sum(0 < r[k]["rec"] < r["chars"] for r in rs),
                    "none": sum(r[k]["rec"] == 0 for r in rs),
                    "utt_full": sum(r[k]["rec"] == r["chars"] for r in utt),
                    "utt_partial": sum(0 < r[k]["rec"] < r["chars"] for r in utt),
                    "utt_none": sum(r[k]["rec"] == 0 for r in utt),
                    "kept_ok_pct": round(100 * sum(r[k]["kept_ok"] for r in rs) / max(1, ok), 1),
                    "new_err": sum(r[k]["err"] for r in rs)}
        return s
    return {"all": agg(rows), **{v: agg([r for r in rows if r["video"] == v]) for v in sorted({r["video"] for r in rows})}}


# ---------------------------------------------------------------- stage 2

def base_tokens(v) -> list:
    """Live transcript tokens: dicts {n (normalised), raw, t0, t1, added}."""
    hw = raw_words([f["text"] for f in v["kept"]])
    H, toks, pos = v["H"], [], 0
    raw_seen = set()
    for w in hw:
        n = len(w["w"])
        t0, t1 = H["t0"][pos], H["t1"][pos + n - 1]
        pos += n
        if w["ti"] in raw_seen:                      # one raw token -> several normalised words: keep it once
            toks[-1]["n"] += w["w"]; toks[-1]["t1"] = t1
            continue
        raw_seen.add(w["ti"])
        toks.append({"n": w["w"], "raw": w["raw"], "t0": t0, "t1": t1, "added": None})
    assert "".join(t["n"] for t in toks) == H["text"]
    return toks


def add_window(toks, cands, a_ms, b_ms, gid, per_word=False, novelty=True, reach_ms=1000):
    """cands: list of (source name, [(n, raw, t0, t1)]). A word is new when fewer than half of its characters are
    found (LCS) in the transcript already there within reach_ms of the word itself (live text + words added so far); new
    words are put in at their time. Matching against the word's own neighbourhood, not the whole window, keeps the
    test equally strict for every window length. Consecutive new words form one group, or one group per word with
    per_word; novelty=False takes every word as new (for the word-level Oracle). Returns the added groups."""
    groups = []
    for src, words in cands:
        if not words:
            continue
        novel = []
        for w in words:
            if not novelty:
                novel.append(True)
                continue
            base = "".join(t["n"] for t in toks if t["t1"] >= w[2] - reach_ms and t["t0"] <= w[3] + reach_ms)
            novel.append(float(lcs_matched(base, w[0]).mean()) < 0.5)
        k = 0
        while k < len(words):
            if not novel[k]:
                k += 1
                continue
            e = k
            while not per_word and e + 1 < len(words) and novel[e + 1]:
                e += 1
            g = {"id": f"{gid}:{src}:{k}", "src": src, "words": words[k:e + 1], "t0": words[k][2]}
            groups.append(g)
            for w in words[k:e + 1]:
                at = 0
                for q, t in enumerate(toks):
                    if t["t0"] <= w[2]:
                        at = q + 1
                toks.insert(at, {"n": w[0], "raw": w[1], "t0": w[2], "t1": w[3], "added": g["id"]})
            k = e + 1
    return groups


def non_filler_groups(groups) -> set:
    """Ids of added groups with at least one word that is not a backchannel or filler (error_types.FILLERS)."""
    return {g["id"] for g in groups if not fillers_only([w[0] for w in g["words"]])}


def run_stage2(v, windows, asr, mode, keep=None, per_word=False, novelty=True, reach_ms=1000) -> tuple:
    toks = base_tokens(v)
    groups = []
    for a, b, jid in windows:
        r = asr[jid]
        if mode == "auto_mix":
            names = ["mix"]
        else:
            names = ["s1", "s2"]
            if mode == "auto_energy":
                lv = r["rms_raw"]
                names = [n for n, x in zip(names, lv) if 20 * np.log10(x / max(lv)) > -20]
        cands = [(n, timed_tokens(r[n]["words"], r[n]["text"], a, b)) for n in names]
        groups += add_window(toks, cands, a, b, jid, per_word, novelty, reach_ms)
    if keep is not None:
        toks = [t for t in toks if t["added"] is None or t["added"] in keep]
        groups = [g for g in groups if g["id"] in keep]
    return toks, groups


def evaluate(v, toks, groups, kocer=True) -> dict:
    """Realign the merged transcript with the reference.
      recovered     reference characters the live transcript had deleted that are matched now (by an added character
                    or by a live character the additions moved there; the live text itself never changes)
      damaged       reference characters the live transcript had right that are not matched now
                    (both are reference-side counts: a shift between equal characters can count once on each side;
                    recovered - damaged is the net change)
      added_eq      added characters matched to a reference character the live transcript had deleted (precision:
                    new content); an added duplicate that takes a live word's match gets no credit here
      added_any_eq  added characters matched to any reference character"""
    R = v["R"]["text"]
    hyp = "".join(t["n"] for t in toks)
    ops = align(R, hyp)
    owner = []
    for t in toks:
        owner += [t["added"]] * len(t["n"])
    g_eq, g_n = collections.Counter(), collections.Counter()
    now_eq = np.zeros(len(R), bool)
    any_eq = 0
    for op, i, j in ops:
        if op == "eq":
            now_eq[i] = True
        if j is None or owner[j] is None:
            continue
        g_n[owner[j]] += 1
        if op == "eq":
            any_eq += 1
            if v["deleted"][i]:
                g_eq[owner[j]] += 1
    rec = v["deleted"] & now_eq
    c = {k: sum(op == k for op, _, _ in ops) for k in ("sub", "del", "ins")}
    ko = {"kocer": None, "kocer_ops": {}, "kocer_ref_len": 0}
    if kocer:
        rw = raw_words(v["cues"])
        hw = raw_words([" ".join(t["raw"] for t in toks)])
        assert "".join(w["w"] for w in hw) == hyp
        ko = kocer_scores(anchor_chunks(ops, rw, hw, [x for c_ in v["cues"] for x in c_.split()],
                                        [t["raw"] for t in toks]))
    gs = [{"id": g["id"], "eq": g_eq[g["id"]], "n": g_n[g["id"]]} for g in groups]
    return {"errors": sum(c.values()), "ref_chars": len(R), "ops": c, "kocer": ko["kocer"],
            "kocer_errors": sum(ko["kocer_ops"].values()), "kocer_ref_len": ko["kocer_ref_len"],
            "added_chars": sum(g_n.values()), "added_eq": sum(g_eq.values()), "added_any_eq": any_eq,
            "groups": len(groups),
            "groups_ok": sum(1 for g in gs if g["n"] and g["eq"] / g["n"] >= 0.5),
            "recovered": int(rec.sum()), "deleted": int(v["deleted"].sum()),
            "recovered_a": int((rec & v["a_del"]).sum()), "deleted_a": int(v["a_del"].sum()),
            "damaged": int((v["orig_ok"] & ~now_eq).sum()), "orig_ok": int(v["orig_ok"].sum()),
            "group_scores": gs}


def stage2(plan, asr, jobs, vids, sep_times) -> dict:
    out = {}
    for key, per in plan["stage2"].items():
        res = {}
        for mode in ("auto", "auto_energy", "auto_nofill", "auto_mix", "oracle", "oracle_word", "oracle_word_all"):
            rv = {}
            for name, v in vids.items():
                ws = per[name]["windows"]
                if mode == "auto_nofill":
                    toks, groups = run_stage2(v, ws, asr, "auto")
                    toks, groups = run_stage2(v, ws, asr, "auto", non_filler_groups(groups))
                elif mode.startswith("oracle"):
                    kw = {"per_word": mode != "oracle", "novelty": mode != "oracle_word_all"}
                    toks, groups = run_stage2(v, ws, asr, "auto", **kw)
                    ev = evaluate(v, toks, groups, kocer=False)
                    keep = {g["id"] for g in ev["group_scores"] if g["n"] and g["eq"] / g["n"] >= 0.5}
                    toks, groups = run_stage2(v, ws, asr, "auto", keep, **kw)
                else:
                    toks, groups = run_stage2(v, ws, asr, mode)
                ev = evaluate(v, toks, groups)
                ev["examples"] = examples(v, toks, groups, ev) if mode == "auto" and key == PRIMARY else None
                ev["window_s"] = round(sum(b - a for a, b, _ in ws) / 1000, 1)
                ev["sep_s"] = 0 if mode == "auto_mix" else round(sum(sep_times.get(j, 0) for _, _, j in ws), 2)
                kinds = ("mix",) if mode == "auto_mix" else ("s1", "s2")
                ev["asr_s"] = round(sum(asr[j][k]["s"] for _, _, j in ws for k in kinds), 2)
                rv[name] = ev
            res[mode] = rv
        out[key] = res
    return out


def examples(v, toks, groups, ev) -> list:
    R, hyp = v["R"]["text"], "".join(t["n"] for t in toks)
    score = {g["id"]: g for g in ev["group_scores"]}
    out = []
    for g in groups:
        s = score[g["id"]]
        k = next(q for q, t in enumerate(toks) if t["added"] == g["id"])
        ctx = " ".join(("[" + t["n"] + "]") if t["added"] == g["id"] else t["n"]
                       for t in toks[max(0, k - 6):k + 8])
        tt = np.asarray(v["R"]["t"])
        i = int(np.argmin(np.abs(tt - g["t0"])))
        out.append({"t_ms": round(g["t0"]), "added": " ".join(w[1] for w in g["words"]), "src": g["src"],
                    "eq": s["eq"], "n": s["n"], "context": ctx, "ref_near": R[max(0, i - 15):i + 15]})
    return out


def pool(rv) -> dict:
    t = collections.Counter()
    for ev in rv.values():
        for k in ("errors", "ref_chars", "kocer_errors", "kocer_ref_len", "added_chars", "added_eq", "added_any_eq", "groups",
                  "groups_ok", "recovered", "deleted", "recovered_a", "deleted_a", "damaged", "orig_ok"):
            t[k] += ev[k]
        for k, x in ev["ops"].items():
            t["op_" + k] += x
        t["window_s"] += ev["window_s"]; t["sep_s"] += ev["sep_s"]; t["asr_s"] += ev["asr_s"]
    return {"cer": round(100 * t["errors"] / t["ref_chars"], 2), "kocer": round(100 * t["kocer_errors"] / t["kocer_ref_len"], 2),
            "ops": {k: t["op_" + k] for k in ("sub", "del", "ins")},
            "added_chars": t["added_chars"], "precision_chars_pct": round(100 * t["added_eq"] / max(1, t["added_chars"]), 1),
            "precision_any_pct": round(100 * t["added_any_eq"] / max(1, t["added_chars"]), 1),
            "net_fixed_chars": t["recovered"] - t["damaged"],
            "groups": t["groups"], "precision_groups_pct": round(100 * t["groups_ok"] / max(1, t["groups"]), 1),
            "recall_all_del_pct": round(100 * t["recovered"] / max(1, t["deleted"]), 1),
            "recall_a_del_pct": round(100 * t["recovered_a"] / max(1, t["deleted_a"]), 1),
            "damage_pct": round(100 * t["damaged"] / max(1, t["orig_ok"]), 2), "damaged_chars": t["damaged"],
            "window_s": round(t["window_s"], 1), "sep_s": round(t["sep_s"], 2), "asr_s": round(t["asr_s"], 2)}


MODE_NAMES = {"auto": "자동: 두 출력", "auto_energy": "자동: 레벨 필터", "auto_nofill": "자동: 맞장구만인 추가 제외",
              "auto_mix": "대조: 혼합 재인식", "oracle": "Oracle: 묶음별 자막 확인",
              "oracle_word": "Oracle: 단어별 자막 확인", "oracle_word_all": "Oracle: 단어별, 새 말 판정 없이"}


def md(rep) -> str:
    """score.json as Markdown tables (stage 1 all videos, stage 2 all videos, stage 2 per video for the primary)."""
    L = ["## 1단계 — 누락 구간을 알고 분리 (전체 3편)", "",
         "| 조건@패딩 | 구간 | 누락 글자 | 복구율 % 혼합 / 분리 두 출력 / 분리 Oracle / 전체 Oracle | "
         "통째 누락 발화 완전·부분·미복구: 혼합 | 분리 두 출력 | 정상 글자 유지 % 혼합 / 분리 두 출력 | "
         "대체·삽입 글자: 같은 구간 실시간 / 혼합 / 분리 두 출력(합) | 두 출력 중복 창 % | 우연 수준 % 혼합 / 분리 두 출력 (섞은 대조) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, sm in rep["stage1"].items():
        a, ch = sm["all"], rep.get("stage1_chance", {}).get(k, {})
        u = {m: f"{a[m]['utt_full']}·{a[m]['utt_partial']}·{a[m]['utt_none']}" for m in ("mix", "sep_both")}
        L.append(f"| {k} | {a['runs']} | {a['chars']} | {a['mix']['rec_pct']} / {a['sep_both']['rec_pct']} / "
                 f"{a['sep_oracle']['rec_pct']} / {a['any_oracle']['rec_pct']} | {u['mix']} | {u['sep_both']} | "
                 f"{a['mix']['kept_ok_pct']} / {a['sep_both']['kept_ok_pct']} | {a['live_err']} / {a['mix']['new_err']} / "
                 f"{a['sep_both']['new_err']} | {a['dup_windows_pct']} | {ch.get('mix', '-')} / {ch.get('sep_both', '-')} |")
    head = ["| 조건@패딩 | 방식 | 처리 창 s | CER | kocer | 대체/누락/삽입 | 추가 글자 | 정밀도 % 누락 자리 / 자막 어디든 / 묶음 | "
            "누락 복구 % 전체 / A형 | 손상 글자(%) | 순 개선 글자 | 분리 s | 재인식 s |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def row(k, name, p):
        o = p["ops"]
        return (f"| {k} | {name} | {p['window_s']} | {p['cer']} | {p['kocer']} | {o['sub']}/{o['del']}/{o['ins']} | "
                f"{p['added_chars']} | {p['precision_chars_pct']} / {p['precision_any_pct']} / {p['precision_groups_pct']} | "
                f"{p['recall_all_del_pct']} / {p['recall_a_del_pct']} | {p['damaged_chars']} ({p['damage_pct']}) | "
                f"{p['net_fixed_chars']} | {p['sep_s']} | {p['asr_s']} |")
    L += ["", "## 2단계 — 겹침 탐지만으로 자동 추가 (전체 3편)", ""] + head
    L.append(row("—", "기준(실시간 전사)", rep["baseline"]["all"]))
    for k, res in rep["stage2"].items():
        for m, pv in res.items():
            L.append(row(k, MODE_NAMES.get(m, m), pv["all"]))
    pk = rep["primary"]
    L += ["", f"## 2단계 영상별 — {pk}", ""] + head
    vids = [n for n in rep["baseline"] if n != "all"]
    for n in vids:
        L.append(row(n, "기준(실시간 전사)", rep["baseline"][n]))
        for m, pv in rep["stage2"].get(pk, {}).items():
            L.append(row(n, MODE_NAMES.get(m, m), pv[n]))
    ss_, as_ = rep["sep_stats"], rep["asr_stats"]
    L += ["", f"분리 RTF {ss_.get('rtf')}, 최대 할당 {ss_.get('peak_allocated_gb')} GB · "
              f"재인식 RTF {as_.get('rtf')}, 최대 할당 {as_.get('peak_allocated_gb')} GB", ""]
    return "\n".join(L)


def score(out_dir, cfg_path):
    plan, asr, jobs, vids = load(out_dir, cfg_path)
    with open(os.path.join(out_dir, "sep_stats.json")) as f:
        sst = json.load(f)
    with open(os.path.join(out_dir, "asr_stats.json")) as f:
        ast = json.load(f)
    sep_times = {x["id"]: x["sep_s"] for x in sst["times"]}
    s1 = stage1(plan, asr, jobs, vids)
    s1sum = {k: summarise1(rows) for k, rows in s1.items()}
    chance = {}
    for cond in plan["conds"]:
        for pad in plan["pads"]:
            key, one = f"{cond}@{pad}", {**plan, "conds": [cond], "pads": [pad]}
            reps = [summarise1(stage1(one, shuffled_asr(plan, asr, cond, pad, random.Random(seed)), jobs, vids)[key])
                    ["all"] for seed in (1, 2, 3)]
            chance[key] = {m: round(sum(r[m]["rec_pct"] for r in reps) / len(reps), 1)
                           for m in ("mix", "sep_both", "sep_oracle", "any_oracle")}
    s2 = stage2(plan, asr, jobs, vids, sep_times)
    base = {}
    for name, v in vids.items():
        toks = base_tokens(v)
        base[name] = evaluate(v, toks, [])
    s2sum = {k: {m: {"all": pool(rv), **{n: pool({n: ev}) for n, ev in rv.items()}} for m, rv in res.items()}
             for k, res in s2.items()}
    rep = {"baseline": {"all": pool({n: {**e, "window_s": 0, "sep_s": 0, "asr_s": 0} for n, e in base.items()}),
                        **{n: pool({n: {**e, "window_s": 0, "sep_s": 0, "asr_s": 0}}) for n, e in base.items()}},
           "stage1": s1sum, "stage1_chance": chance, "stage2": s2sum, "primary": PRIMARY,
           "sep_stats": {k: v for k, v in sst.items() if k != "times"}, "asr_stats": ast,
           "video_s": {n: v["dur_ms"] / 1000 for n, v in vids.items()}}
    with open(os.path.join(out_dir, "score.json"), "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "score.md"), "w") as f:
        f.write(md(rep))
    ex = []
    for name, ev in s2[PRIMARY]["auto"].items():
        for e in ev["examples"] or []:
            ex.append({"video": name, **e})
    rng = random.Random(5)
    good = [e for e in ex if e["n"] and e["eq"] / e["n"] >= 0.8]
    bad = [e for e in ex if e["eq"] == 0]
    pick = rng.sample(good, min(10, len(good))) + rng.sample(bad, min(10, len(bad)))
    with open(os.path.join(out_dir, "examples.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["kind", "video", "time", "added", "source", "matched/chars", "context", "subtitle_near"])
        for e in pick:
            mm, ss = divmod(e["t_ms"] // 1000, 60)
            w.writerow(["success" if e["eq"] else "wrong", e["video"], f"{mm}:{ss:02d}", e["added"], e["src"],
                        f"{e['eq']}/{e['n']}", e["context"], e["ref_near"]])
    with open(os.path.join(out_dir, "stage1_rows.json"), "w") as f:
        json.dump({k: [{kk: vv for kk, vv in r.items()} for r in rows] for k, rows in s1.items()}, f,
                  ensure_ascii=False, default=lambda o: sorted(o) if isinstance(o, set) else str(o))
    print(json.dumps({"baseline": rep["baseline"]["all"], "s1": {k: {m: s["all"][m]["rec_pct"] for m in
                      ("mix", "sep_both", "sep_oracle", "any_oracle")} for k, s in s1sum.items()},
                      "s2": {k: {m: (r["all"]["cer"], r["all"]["precision_chars_pct"], r["all"]["recall_a_del_pct"])
                                 for m, r in v.items()} for k, v in s2sum.items()}}, ensure_ascii=False, indent=1))
