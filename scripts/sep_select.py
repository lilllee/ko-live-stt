"""Phase-3 task 4: automatic selection of separated-output words to add, on the saved PoC outputs (no new separation).

  OMP_NUM_THREADS=2 envs/analysis/bin/python scripts/sep_select.py OUT_DIR [--sep results/sep_poc]
                                                                  [--cfg results/missing_analysis/config.json]
                                                                  [--extra-features CSV] [--rule-min F=V1,V2,...]

Candidates: the primary condition's windows (scripts/sep_score.PRIMARY, declared before any of this) and both separated
outputs. Words not already in the transcript are grouped as in sep_score.add_window; two generation rules are compared:
  char1s  a word is new when < 50 % of its characters are found within 1 s of it (the PoC's rule)
  word03  the same within 0.3 s of the word's own time (word-time alignment; no speaker identity is used, see report)
The original finals are never changed; selected groups are added as extra words at their time.
Features per group (no subtitle): duration, characters, words, second-speaker probability of the live diarizer
(mean second-largest speaker probability and share of frames >= 0.5, 80 ms frames), share already found in the live
text nearby (novel_share), share found in the other separated output (other_share) and in the mixture re-transcription
(mix_share), share of the span inside live utterances (live_cover), output level vs the other output (level_db),
backchannel/filler only, window length. ASR log-probabilities were not stored by the PoC: not used by default;
--extra-features joins more per-group columns (CSV keyed by gen, id, e.g. scripts/sep_conf.py's Cohere confidence) into
the features of every selector, and --rule-min FEATURE=V1,V2,... adds a minimum on that feature to the rule's grid.
Label (subtitle, for training and scoring only): >= 50 % of the group's characters match reference characters the
live transcript had deleted (sep_score.evaluate with every group added).
Selectors, leave one video out (train / tune on two, evaluate on the third, each video once):
  rule    thresholds on characters, second-speaker probability, other_share, novel_share, filler, level
  logreg  logistic regression on the standardised features, threshold tuned on the training videos
  both pick the setting with the most net fixed characters (2 * matched - added) at >= 70 % precision on the training
  groups, and add nothing when no setting reaches it.
Compared under the same alignment: original (nothing added), auto (every group, the PoC's rule), rule, logreg,
oracle (groups the subtitle confirms). Pass (work order): pooled precision >= 70 % and pooled CER < the original's.
Writes OUT_DIR/features.csv, select.json, select.md, review.csv (added groups the subtitle does not confirm: listen
before calling them errors) and gen.json (what candidate generation already loses).
"""
import argparse
import csv
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts import sep_score as ss  # noqa: E402
from scripts.error_types import fillers_only, lcs_matched  # noqa: E402

FRAME_MS = 80
GEN = {"char1s": 1000, "word03": 300}
FEATS = ["log_chars", "dur_s", "n_words", "p2_mean", "p2_frac", "novel_share", "other_share", "mix_share",
         "live_cover", "level_db", "filler", "window_s"]
RULE_GRID = {"min_chars": [1, 2, 3, 4, 6, 8], "min_p2": [0.0, 0.1, 0.2, 0.3, 0.5], "max_other": [1.0, 0.7, 0.5, 0.3],
             "max_novel": [0.5, 0.3, 0.1], "drop_filler": [False, True], "min_level": [-99.0, -10.0, -6.0]}


# ---------------------------------------------------------------- helpers (tested)

def second_speaker(P, t0, t1) -> dict:
    """Mean second-largest speaker probability over the frames of [t0, t1) ms (at least the frame at t0) and the share
    of those frames where it is >= 0.5."""
    f0 = int(t0 // FRAME_MS)
    f1 = max(f0 + 1, int(-(-t1 // FRAME_MS)))
    seg = P[f0:f1]
    if len(seg) == 0:
        return {"p2_mean": 0.0, "p2_frac": 0.0}
    p2 = np.sort(seg, axis=1)[:, -2]
    return {"p2_mean": round(float(p2.mean()), 3), "p2_frac": round(float((p2 >= 0.5).mean()), 3)}


def logreg_fit(X, y, l2=1.0, iters=50) -> dict:
    """L2-regularised logistic regression by Newton steps; X is standardised here (mean / std kept in the model)."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    R = l2 * np.eye(Z.shape[1])
    R[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + R @ w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + R
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return {"w": w, "mu": mu, "sd": sd}


def logreg_predict(m, X) -> np.ndarray:
    Z = np.c_[np.ones(len(X)), (X - m["mu"]) / m["sd"]]
    return 1 / (1 + np.exp(-Z @ m["w"]))


def _objective(keep, eq, n, min_prec):
    a, e = n[keep].sum(), eq[keep].sum()
    if a == 0 or e / a < min_prec:
        return None
    return 2 * e - a


def pick_threshold(scores, eq, n, min_prec=0.7) -> float:
    """Score threshold (keep score >= thr) with the most net fixed characters (2 * matched - added) among those with
    precision >= min_prec; ties go to the higher threshold. inf (keep nothing) when none reaches min_prec."""
    best, thr = None, np.inf
    for t in sorted(set(scores.tolist()), reverse=True):
        o = _objective(scores >= t, eq, n, min_prec)
        if o is not None and (best is None or o > best):
            best, thr = o, t
    return thr


def apply_rule(rule, F) -> np.ndarray:
    if rule is None:
        return np.zeros(len(F["chars"]), bool)
    k = (F["chars"] >= rule["min_chars"]) & (F["p2_mean"] >= rule["min_p2"]) & \
        (F["other_share"] <= rule["max_other"]) & (F["novel_share"] <= rule["max_novel"]) & \
        (F["level_db"] >= rule["min_level"])
    if rule["drop_filler"]:
        k &= F["filler"] < 0.5
    for key, v in rule.items():                       # --rule-min: "min:<feature>"
        if key.startswith("min:"):
            k &= F[key[4:]] >= v
    return k


def pick_rule(F, eq, n, min_prec=0.7, grid=RULE_GRID):
    """The grid setting with the most net fixed characters at >= min_prec (None = add nothing). Ties go to the
    setting that adds fewer characters."""
    best, out = None, None
    keys = list(grid)
    for vals in itertools.product(*[grid[k] for k in keys]):
        rule = dict(zip(keys, vals))
        keep = apply_rule(rule, F)
        o = _objective(keep, eq, n, min_prec)
        if o is None:
            continue
        cand = (o, -int(n[keep].sum()))
        if best is None or cand > best:
            best, out = cand, rule
    return out


def auc(scores, y) -> float:
    """P(score of a positive > score of a negative), ties count half."""
    pos, neg = scores[y == 1], scores[y == 0]
    if not len(pos) or not len(neg):
        return None
    return round(float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()), 3)


def top_precision(scores, eq, n, share) -> float:
    """Character precision of the top `share` of groups by score."""
    k = max(1, int(round(share * len(scores))))
    top = np.argsort(-scores, kind="stable")[:k]
    return precision(int(eq[top].sum()), int(n[top].sum()))


def load_extra(path) -> tuple:
    """Extra per-group features: CSV with columns gen, id and numeric feature columns -> (columns, {(gen, id): row})."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cols = [c for c in rows[0] if c not in ("gen", "id")]
    return cols, {(r["gen"], r["id"]): {c: float(r[c]) for c in cols} for r in rows}


def join_extra(feats, table, gen) -> None:
    """Adds the extra columns to each group's features in place; every group must have them."""
    for f in feats:
        if (gen, f["id"]) not in table:
            raise KeyError(f"no extra features for {gen} {f['id']}")
        f.update(table[(gen, f["id"])])


def folds(names) -> list:
    return [(v, [x for x in names if x != v]) for v in names]


def precision(eq, added):
    return round(100.0 * eq / added, 1) if added else None


# ---------------------------------------------------------------- features

def live_spans(v) -> list:
    return [(f["start_ms"], f["end_ms"]) for f in v["kept"] if "start_ms" in f and "end_ms" in f]


def cover(spans, a, b) -> float:
    if b <= a:
        return float(any(s <= a <= e for s, e in spans))
    return sum(max(0, min(b, e) - max(a, s)) for s, e in spans) / (b - a)


def found(short, long) -> float:
    return ss.found_share(short, long)


def group_features(v, live, P, spans, windows, asr, g) -> dict:
    jid = g["id"].split(":")[0]
    a, b = next((x, y) for x, y, j in windows if j == jid)
    r = asr[jid]
    other = "s2" if g["src"] == "s1" else "s1"
    text = "".join(w[0] for w in g["words"])
    t0, t1 = g["words"][0][2], g["words"][-1][3]
    near = "".join(t["n"] for t in live if t["t1"] >= t0 - 1000 and t["t0"] <= t1 + 1000)
    lv = r["rms_raw"]
    level = 20 * np.log10(max(lv[0 if g["src"] == "s1" else 1], 1e-9) / max(max(lv), 1e-9))
    return {"video": v["name"], "id": g["id"], "src": g["src"], "t0_ms": round(t0), "t1_ms": round(t1),
            "text": " ".join(w[1] for w in g["words"]), "chars": len(text), "log_chars": float(np.log1p(len(text))),
            "dur_s": round((t1 - t0) / 1000, 3), "n_words": len(g["words"]), **second_speaker(P, t0, t1),
            "novel_share": round(found(text, near), 3),
            "other_share": round(found(text, ss.flat(r[other]["text"])), 3),
            "mix_share": round(found(text, ss.flat(r["mix"]["text"])), 3),
            "live_cover": round(cover(spans, t0, t1), 3), "level_db": round(float(level), 2),
            "filler": float(fillers_only([w[0] for w in g["words"]])), "window_s": round((b - a) / 1000, 2)}


# ---------------------------------------------------------------- pipeline

def merged(v, windows, asr, reach, keep=None, kocer=True):
    toks, groups = ss.run_stage2(v, windows, asr, "auto", keep, reach_ms=reach)
    return ss.evaluate(v, toks, groups, kocer=kocer), groups


def summarise(ev) -> dict:
    return {"errors": ev["errors"], "ref_chars": ev["ref_chars"], "cer": round(100.0 * ev["errors"] / ev["ref_chars"], 2),
            "kocer": None if ev["kocer"] is None else round(100.0 * ev["kocer"], 2),
            "groups": ev["groups"], "added_chars": ev["added_chars"], "added_eq": ev["added_eq"],
            "added_any_eq": ev["added_any_eq"], "precision": precision(ev["added_eq"], ev["added_chars"]),
            "precision_any": precision(ev["added_any_eq"], ev["added_chars"]), "recovered": ev["recovered"],
            "deleted": ev["deleted"], "recall": round(100.0 * ev["recovered"] / max(ev["deleted"], 1), 1),
            "damaged": ev["damaged"]}


def pooled(rows) -> dict:
    s = {k: sum(r[k] for r in rows) for k in ("errors", "ref_chars", "added_chars", "added_eq", "added_any_eq",
                                              "recovered", "deleted", "damaged", "groups")}
    s.update(cer=round(100.0 * s["errors"] / s["ref_chars"], 2), precision=precision(s["added_eq"], s["added_chars"]),
             precision_any=precision(s["added_any_eq"], s["added_chars"]),
             recall=round(100.0 * s["recovered"] / max(s["deleted"], 1), 1))
    return s


def in_window_deleted(v, windows, pad_ms=500) -> int:
    t = np.asarray(v["R"]["t"], float)
    inside = np.zeros(len(t), bool)
    for a, b, _ in windows:
        inside |= (t >= a - pad_ms) & (t <= b + pad_ms)
    return int((v["deleted"] & inside).sum())


def run(out_dir, sep_dir, cfg_path, extra_path=None, rule_min=None):
    os.makedirs(out_dir, exist_ok=True)
    cols, table = load_extra(extra_path) if extra_path else ([], {})
    feats = FEATS + cols
    grid = {**RULE_GRID, **{f"min:{k}": v for k, v in (rule_min or {}).items()}}
    plan, asr, jobs, vids = ss.load(sep_dir, cfg_path)
    with open(cfg_path) as f:
        cfgs = {c["name"]: c for c in json.load(f)}
    names = list(vids)
    per = plan["stage2"][ss.PRIMARY]
    res = {"condition": ss.PRIMARY, "gen": {}, "select": {}, "rules": {}}
    if extra_path:
        res["extra"] = {"path": extra_path, "features": cols, "rule_min": rule_min or {}}
    feats_all, review = [], []
    for gen, reach in GEN.items():
        rows, labels = {}, {}
        gen_rep = {}
        for name in names:
            v = vids[name]
            v["name"] = name
            ws = per[name]["windows"]
            P = np.load(os.path.join(ROOT, cfgs[name]["diar_probs"]))
            ev_all, groups = merged(v, ws, asr, reach, kocer=False)
            sc = {g["id"]: g for g in ev_all["group_scores"]}
            live = ss.base_tokens(v)
            fs = [group_features(v, live, P, live_spans(v), ws, asr, g) for g in groups]
            if cols:
                join_extra(fs, table, gen)
            for f in fs:
                f.update(gen=gen, eq=sc[f["id"]]["eq"], n=sc[f["id"]]["n"],
                         label=int(sc[f["id"]]["n"] > 0 and sc[f["id"]]["eq"] / sc[f["id"]]["n"] >= 0.5))
            rows[name] = fs
            ora = {f["id"] for f in fs if f["label"]}
            ev_ora, _ = merged(v, ws, asr, reach, keep=ora, kocer=False)
            gen_rep[name] = {"groups": len(fs), "chars": sum(f["n"] for f in fs), "deleted": ev_all["deleted"],
                             "deleted_in_windows": in_window_deleted(v, ws),
                             "pool_precision": precision(ev_all["added_eq"], ev_all["added_chars"]),
                             "pool_recovered_all_added": ev_all["recovered"],
                             "pool_recovered_oracle": ev_ora["recovered"],
                             "oracle_cer": round(100.0 * ev_ora["errors"] / ev_ora["ref_chars"], 2)}
        res["gen"][gen] = gen_rep
        feats_all += [f for name in names for f in rows[name]]
        # leave one video out
        sel_rows = {k: [] for k in ("original", "auto", "rule", "logreg", "oracle")}
        res["rules"][gen] = {}
        oof = []                                       # out-of-fold logistic scores (each video scored by the others)
        for ev_name, train in folds(names):
            tr = [f for t in train for f in rows[t]]
            te = rows[ev_name]
            F_tr = {k: np.array([f[k] for f in tr], float) for k in feats + ["chars"]}
            F_te = {k: np.array([f[k] for f in te], float) for k in feats + ["chars"]}
            eq_tr, n_tr = np.array([f["eq"] for f in tr]), np.array([f["n"] for f in tr])
            rule = pick_rule(F_tr, eq_tr, n_tr, grid=grid)
            keep_rule = {f["id"] for f, k in zip(te, apply_rule(rule, F_te)) if k}
            X_tr = np.c_[[F_tr[k] for k in feats]].T
            X_te = np.c_[[F_te[k] for k in feats]].T
            m = logreg_fit(X_tr, np.array([f["label"] for f in tr], float))
            thr = pick_threshold(logreg_predict(m, X_tr), eq_tr, n_tr)
            p_te = logreg_predict(m, X_te)
            oof += [(float(p), f) for p, f in zip(p_te, te)]
            keep_lr = {f["id"] for f, p in zip(te, p_te) if p >= thr}
            res["rules"][gen][ev_name] = {"rule": rule, "logreg_threshold": None if np.isinf(thr) else round(float(thr), 4),
                                          "logreg_weights": dict(zip(["bias"] + feats, np.round(m["w"], 3).tolist())),
                                          "train_groups": len(tr), "train_positive": int(sum(f["label"] for f in tr))}
            v = vids[ev_name]
            ws = per[ev_name]["windows"]
            for sel, keep in (("original", set()), ("auto", None), ("rule", keep_rule), ("logreg", keep_lr),
                              ("oracle", {f["id"] for f in te if f["label"]})):
                ev, _ = merged(v, ws, asr, GEN[gen], keep=keep)
                sel_rows[sel].append({"video": ev_name, **summarise(ev)})
                if sel in ("rule", "logreg") and gen == "char1s":
                    for f in te:
                        if f["id"] in (keep or set()) and not f["label"]:
                            review.append({"selector": sel, "video": ev_name, "t0_s": round(f["t0_ms"] / 1000, 2),
                                           "t1_s": round(f["t1_ms"] / 1000, 2), "added": f["text"], "src": f["src"],
                                           "eq": f["eq"], "n": f["n"], "heard": "", "note": ""})
        res["select"][gen] = {k: {"per_video": rs, "pooled": pooled(rs)} for k, rs in sel_rows.items()}
        allf = [f for name in names for f in rows[name]]
        y = np.array([f["label"] for f in allf])
        sc = np.array([p for p, _ in oof])
        eq_o, n_o = np.array([f["eq"] for _, f in oof]), np.array([f["n"] for _, f in oof])
        res.setdefault("diagnostics", {})[gen] = {
            "groups": len(allf), "positive": int(y.sum()),
            "feature_auc": {k: auc(np.array([f[k] for f in allf], float), y) for k in feats},
            "oof_logreg_auc": auc(sc, np.array([f["label"] for _, f in oof])),
            "oof_top_precision": {f"top{int(100 * q)}%": top_precision(sc, eq_o, n_o, q) for q in (0.05, 0.1, 0.2, 0.3)}}
        base = res["select"][gen]["original"]["pooled"]["cer"]
        for k in ("rule", "logreg"):
            p = res["select"][gen][k]["pooled"]
            p["pass"] = bool(p["precision"] is not None and p["precision"] >= 70.0 and p["cer"] < base)
    with open(os.path.join(out_dir, "select.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "features.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(feats_all[0]))
        w.writeheader()
        w.writerows(feats_all)
    with open(os.path.join(out_dir, "review.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["selector", "video", "t0_s", "t1_s", "added", "src", "eq", "n", "heard", "note"])
        w.writeheader()
        w.writerows(review)
    with open(os.path.join(out_dir, "select.md"), "w") as f:
        f.write(md(res))
    return res


def md(res) -> str:
    L = [f"조건 {res['condition']}", "", "| 후보 생성 | 영상 | 후보 묶음 | 후보 글자 | 삭제 글자 | 그중 창 안 | 모두 추가 시 정밀도 % | "
         "모두 추가 복구 | Oracle 복구 | Oracle CER % |", "|---|---|---|---|---|---|---|---|---|---|"]
    for gen, per in res["gen"].items():
        for name, g in per.items():
            L.append(f"| {gen} | {name} | {g['groups']} | {g['chars']} | {g['deleted']} | {g['deleted_in_windows']} | "
                     f"{g['pool_precision']} | {g['pool_recovered_all_added']} | {g['pool_recovered_oracle']} | "
                     f"{g['oracle_cer']} |")
    L += ["", "| 후보 생성 | 선별 | CER % (합산) | 영상별 CER % | 추가 묶음 | 추가 글자 | 정밀도 % | 정밀도(어디든) % | 재현율 % | "
          "손상 | 순 감소 글자 | 통과 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for gen, sels in res["select"].items():
        base = sels["original"]["pooled"]["errors"]
        for k, r in sels.items():
            p = r["pooled"]
            pv = " · ".join(f"{x['video']} {x['cer']}" for x in r["per_video"])
            L.append(f"| {gen} | {k} | {p['cer']} | {pv} | {p['groups']} | {p['added_chars']} | "
                     f"{'미정' if p['precision'] is None else p['precision']} | "
                     f"{'미정' if p['precision_any'] is None else p['precision_any']} | {p['recall']} | {p['damaged']} | "
                     f"{base - p['errors']} | {p.get('pass', '')} |")
    L += ["", "| 후보 생성 | 묶음 (정답) | 특징별 AUC | 교차 로지스틱 AUC | 점수 상위 5/10/20/30% 정밀도 % |", "|---|---|---|---|---|"]
    for gen, d in res.get("diagnostics", {}).items():
        fa = ", ".join(f"{k} {v}" for k, v in d["feature_auc"].items())
        tp = " / ".join(str(v) for v in d["oof_top_precision"].values())
        L.append(f"| {gen} | {d['groups']} ({d['positive']}) | {fa} | {d['oof_logreg_auc']} | {tp} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sep", default=os.path.join(ROOT, "results", "sep_poc"))
    ap.add_argument("--cfg", default=os.path.join(ROOT, "results", "missing_analysis", "config.json"))
    ap.add_argument("--extra-features", help="CSV with gen, id and more per-group feature columns")
    ap.add_argument("--rule-min", action="append", default=[], metavar="FEATURE=V1,V2,...",
                    help="also try these minimums of an extra feature in the rule grid")
    a = ap.parse_args()
    rule_min = {k: [float(x) for x in v.split(",")] for k, v in (r.split("=", 1) for r in a.rule_min)}
    print(md(run(os.path.abspath(a.out), a.sep, a.cfg, a.extra_features, rule_min)))


if __name__ == "__main__":
    main()
