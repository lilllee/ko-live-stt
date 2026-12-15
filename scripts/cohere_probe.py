"""Phase-3 task 2: what Cohere Transcribe 2.0 under the installed transformers can return (GPU; run with envs/cohere
when no load test is running; it loads its own copy of the model, ~5 GB).

  envs/cohere/bin/python scripts/cohere_probe.py OUT_DIR [--cfg results/missing_analysis/config.json] [--max-finals 250]

A  outputs: short Korean, long (> 35 s: chunked), silence, Korean-English mix, each with plain generate, scores only
   (output_scores + return_dict_in_generate), alignment only (return_alignment_logits) and both: output type, fields,
   shapes, whether the texts agree; compute_transition_scores on the generated part only (prompt, padding and tokens
   after EOS left out) and whether each score step's argmax is the token generated at that step.
B  word log-probabilities: the finals of the three eval sessions re-decoded from the same audio with scores; per word
   the mean and minimum token log-probability; words labelled by aligning all re-decoded text of a video with its
   subtitles (ok = every character matched, inserted = every character inserted). A comparison of distributions only:
   a probability is not an accuracy.
C  batching: 1+1, 1+3, 1+15, 3+5+8 and 4x15 s of real speech, batched vs one at a time: same text, CER between them,
   empty outputs, word start differences, peak memory, time, padding ratio.
D  word times: return_word_timestamp_logits (CTC head, 80 ms) vs return_alignment_logits (+ boundary head, 10 ms) on
   the same finals: worker-format words (engines/word_times.token_times), start/end differences, alignment failures,
   time, and the speaker each word gets from the session's 80 ms diarizer frames (server/mvp/word_speakers rule).
Writes OUT_DIR/probe.json, probe.md, words.csv (B).
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import transformers
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.textnorm import normalize  # noqa: E402
from engines.word_times import token_times  # noqa: E402
from scripts.missing_analysis import align, session_finals  # noqa: E402
from scripts.sub_cer import parse_subs, score_text  # noqa: E402

SR = 16000
MODEL_DIR = os.path.join(ROOT, "models", "cohere-transcribe-2.0")
FRAME_MS = 80


def model_revision():
    d = os.path.join(MODEL_DIR, ".cache", "huggingface", "download")
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".metadata"):
            with open(os.path.join(d, fn)) as f:
                return f.readline().strip()
    return None


class Probe:
    def __init__(self):
        self.proc = AutoProcessor.from_pretrained(MODEL_DIR)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map="cuda").eval()
        self.model.generation_config.max_length = None
        e = self.model.generation_config.eos_token_id
        self.eos = set(e) if isinstance(e, (list, tuple)) else {e}

    def inputs(self, audios):
        inp = self.proc.apply_transcription_request([np.asarray(a, np.float32) for a in audios], language="ko",
                                                    transcript_mode="verbatim", return_tensors="pt")
        idx = inp.pop("audio_chunk_index", None)
        return inp.to(self.model.device, dtype=self.model.dtype), idx

    @torch.inference_mode()
    def gen(self, inp, **kw):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = self.model.generate(**inp, max_new_tokens=448, **kw)
        torch.cuda.synchronize()
        return out, time.perf_counter() - t

    def texts(self, seqs, idx):
        return [t.strip() for t in self.proc.decode(seqs, skip_special_tokens=True, audio_chunk_index=idx)]


def describe(out) -> dict:
    if isinstance(out, torch.Tensor):
        return {"type": "Tensor", "shape": list(out.shape)}
    d = {"type": type(out).__name__, "fields": {}}
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            d["fields"][k] = {"shape": list(v.shape), "dtype": str(v.dtype)}
        elif isinstance(v, (tuple, list)):
            d["fields"][k] = {"len": len(v), "item": list(v[0].shape) if len(v) and isinstance(v[0], torch.Tensor) else
                              type(v[0]).__name__ if len(v) else None}
        elif v is None:
            d["fields"][k] = None
        else:
            sub = {kk: list(vv.shape) for kk, vv in getattr(v, "items", lambda: [])() if isinstance(vv, torch.Tensor)}
            d["fields"][k] = {"type": type(v).__name__, **({"tensors": sub} if sub else {})}
    return d


def generated_logprobs(p, out, prompt_len):
    """Per row: [(token id, log-prob)] of the generated tokens up to and including the first EOS (prompt, padding and
    anything after EOS left out), and whether every step's argmax was the generated token."""
    seqs = out.sequences
    ts = p.model.compute_transition_scores(seqs, out.scores, normalize_logits=True)
    gen = seqs[:, prompt_len:]
    rows, argmax_ok, steps_ok = [], True, gen.shape[1] == len(out.scores) == ts.shape[1]
    for b in range(seqs.shape[0]):
        row = []
        for i in range(gen.shape[1]):
            tok = int(gen[b, i])
            if int(out.scores[i][b].argmax()) != tok:
                argmax_ok = False
            row.append((tok, float(ts[b, i])))
            if tok in p.eos:
                break
        rows.append(row)
    return rows, {"steps_match_tokens": bool(steps_ok), "argmax_is_token": argmax_ok}


def word_logprobs(p, row) -> list:
    """[(word, mean log-prob, min log-prob)] for the whitespace words of the decoded text; each character is owned by
    the token whose prefix decode first reaches it."""
    toks = [t for t, _ in row if t not in p.eos]
    lps = [lp for t, lp in row if t not in p.eos]
    dec = p.proc.tokenizer.decode
    text = dec(toks, skip_special_tokens=True)
    owner, prev = [], 0
    for i in range(len(toks)):
        n = len(dec(toks[:i + 1], skip_special_tokens=True))
        owner += [i] * max(0, n - prev)
        prev = max(prev, n)
    owner += [len(toks) - 1] * (len(text) - len(owner))
    out, pos = [], 0
    for w in text.split(" "):
        if w:
            ts = sorted(set(owner[pos:pos + len(w)]))
            vals = [lps[i] for i in ts if 0 <= i < len(lps)]
            if vals:
                out.append((w, float(np.mean(vals)), float(np.min(vals))))
        pos += len(w) + 1
    return out, text


def ref_text(cfg):
    with open(os.path.join(ROOT, cfg["vtt"]), encoding="utf-8-sig") as f:
        return " ".join(c["text"] for c in parse_subs(f.read(), cfg["from_s"], cfg["to_s"]))


def section_a(p, wav, cfgs) -> dict:
    fins = [f for f in session_finals(cfgs[0]["session"]) if (f.get("text") or "").strip()]
    short = next(f for f in fins if 1200 <= f["end_ms"] - f["start_ms"] <= 2500)
    cut = lambda a, ms0, ms1: a[ms0 * SR // 1000:ms1 * SR // 1000]          # noqa: E731
    items = {"short_ko": cut(wav[cfgs[0]["name"]], short["start_ms"], short["end_ms"]),
             "long_40s": wav[cfgs[0]["name"]][60 * SR:100 * SR], "silence_3s": np.zeros(3 * SR, np.float32)}
    for c in cfgs:                                       # a cue with Latin letters inside the eval window
        with open(os.path.join(ROOT, c["vtt"]), encoding="utf-8-sig") as f:
            cues = parse_subs(f.read(), c["from_s"], c["to_s"])
        hit = next((x for x in cues if sum(ch.isascii() and ch.isalpha() for ch in x["text"]) >= 3), None)
        if hit:
            a = int((hit["start_s"] - c["from_s"] - 0.3) * SR)
            items["ko_en_mix"] = wav[c["name"]][max(0, a):int((hit["end_s"] - c["from_s"] + 0.3) * SR)]
            items["ko_en_mix_ref"] = hit["text"]
            break
    out = {}
    for name, audio in items.items():
        if name.endswith("_ref"):
            continue
        inp, idx = p.inputs([audio])
        prompt_len = inp["decoder_input_ids"].shape[1]
        res = {"audio_s": round(len(audio) / SR, 2), "rows": int(inp["input_features"].shape[0]), "prompt_len": prompt_len}
        texts = {}
        for cond, kw in (("plain", {}), ("scores", {"output_scores": True, "return_dict_in_generate": True}),
                         ("alignment", {"return_alignment_logits": True}),
                         ("both", {"return_alignment_logits": True, "output_scores": True})):
            o, dt = p.gen(inp, **kw)
            seqs = o if isinstance(o, torch.Tensor) else o.sequences
            texts[cond] = " ".join(p.texts(seqs, idx))
            r = {"output": describe(o), "s": round(dt, 3), "text": texts[cond]}
            if not isinstance(o, torch.Tensor) and getattr(o, "scores", None) is not None:
                rows, chk = generated_logprobs(p, o, prompt_len)
                r.update(chk, generated_tokens=[len(x) for x in rows],
                         mean_logprob=[round(float(np.mean([lp for _, lp in x])), 3) if x else None for x in rows])
            elif not isinstance(o, torch.Tensor):
                r["scores"] = "not returned"
            res[cond] = r
        res["texts_agree"] = len(set(texts.values())) == 1
        out[name] = res
    if "ko_en_mix_ref" in items:
        out["ko_en_mix"]["subtitle"] = items["ko_en_mix_ref"]
    return out


def section_b(p, wav, cfgs, max_finals) -> tuple:
    rows_out, summary = [], {}
    for c in cfgs:
        fins = [f for f in session_finals(c["session"]) if (f.get("text") or "").strip()][:max_finals]
        words = []
        for f in fins:
            audio = wav[c["name"]][f["start_ms"] * SR // 1000:f["end_ms"] * SR // 1000]
            if len(audio) < SR // 5:
                continue
            inp, idx = p.inputs([audio])
            o, _ = p.gen(inp, output_scores=True, return_dict_in_generate=True)
            if inp["input_features"].shape[0] != 1:
                continue                                  # chunked long audio: rows would need joining; left out
            (row,), _ = generated_logprobs(p, o, inp["decoder_input_ids"].shape[1])
            ws, _ = word_logprobs(p, row)
            words += [{"video": c["name"], "start_ms": f["start_ms"], "word": w, "mean_lp": m, "min_lp": mn}
                      for w, m, mn in ws]
        R = normalize(ref_text(c)).replace(" ", "")
        flat = [normalize(w["word"]).replace(" ", "") for w in words]
        ops = align(R, "".join(flat))
        per_char = {}
        for op, _, j in ops:
            if j is not None:
                per_char[j] = op
        pos = 0
        for w, fl in zip(words, flat):
            kinds = {per_char.get(pos + k) for k in range(len(fl))}
            w["label"] = "skip" if not fl else "ok" if kinds == {"eq"} else "inserted" if kinds == {"ins"} else "mixed"
            pos += len(fl)
        rows_out += words
    for lab in ("ok", "inserted", "mixed"):
        xs = [w for w in rows_out if w["label"] == lab]
        summary[lab] = {"n": len(xs)}
        for k in ("mean_lp", "min_lp"):
            v = np.array([w[k] for w in xs]) if xs else np.zeros(0)
            summary[lab][k] = {"p10": round(float(np.percentile(v, 10)), 3) if len(v) else None,
                               "median": round(float(np.median(v)), 3) if len(v) else None,
                               "p90": round(float(np.percentile(v, 90)), 3) if len(v) else None}
    ok = np.array([w["mean_lp"] for w in rows_out if w["label"] == "ok"])
    ins = np.array([w["mean_lp"] for w in rows_out if w["label"] == "inserted"])
    if len(ok) and len(ins):
        summary["auc_ok_above_inserted_mean_lp"] = round(float((ok[:, None] > ins[None, :]).mean()
                                                               + 0.5 * (ok[:, None] == ins[None, :]).mean()), 3)
    return rows_out, summary


def speech_segments(wav, fins, seconds, n):
    """n cuts of `seconds` of real speech: from the start of finals at least that long (or longer stretches)."""
    out = []
    for f in fins:
        if f["end_ms"] - f["start_ms"] >= seconds * 1000 or seconds >= 8:
            a = f["start_ms"] * SR // 1000
            seg = wav[a:a + seconds * SR]
            if len(seg) == seconds * SR:
                out.append(seg)
        if len(out) == n:
            break
    return out


def section_c(p, wav, cfgs, reps=8) -> dict:
    c = cfgs[1] if len(cfgs) > 1 else cfgs[0]
    fins = [f for f in session_finals(c["session"]) if (f.get("text") or "").strip()]
    a = wav[c["name"]]
    pools = {s: speech_segments(a, fins[k::3], s, reps * 4) for k, s in enumerate((1, 3, 5, 8, 15))}
    out = {}
    for pat in ((1, 1), (1, 3), (1, 15), (3, 5, 8), (15, 15, 15, 15)):
        res = {"exact": 0, "pairs": 0, "cer_sum_err": 0, "cer_sum_ref": 0, "empty_single": 0, "empty_batch": 0,
               "start_diff_ms": [], "t_batch": 0.0, "t_single": 0.0, "peak_batch_gb": 0.0, "peak_single_gb": 0.0,
               "padding": []}
        used = {s: 0 for s in pools}
        for _ in range(reps):
            audios = []
            for s in pat:
                if used[s] >= len(pools[s]):
                    break
                audios.append(pools[s][used[s]])
                used[s] += 1
            if len(audios) != len(pat):
                break
            lens = [len(x) for x in audios]
            res["padding"].append(1 - sum(lens) / (len(lens) * max(lens)))
            torch.cuda.reset_peak_memory_stats()
            inp, idx = p.inputs(audios)
            o, dt = p.gen(inp, return_alignment_logits=True)
            res["peak_batch_gb"] = max(res["peak_batch_gb"], torch.cuda.max_memory_allocated() / 2**30)
            res["t_batch"] += dt
            bt = p.texts(o.sequences, idx)
            bal = p.proc.align_word_timestamps(p.proc.decode(o.sequences, skip_special_tokens=True), o.alignment_logits,
                                               inp["attention_mask"], language="ko", audio_chunk_index=idx)
            for k, au in enumerate(audios):
                torch.cuda.reset_peak_memory_stats()
                i1, x1 = p.inputs([au])
                o1, d1 = p.gen(i1, return_alignment_logits=True)
                res["peak_single_gb"] = max(res["peak_single_gb"], torch.cuda.max_memory_allocated() / 2**30)
                res["t_single"] += d1
                st = p.texts(o1.sequences, x1)[0]
                sal = p.proc.align_word_timestamps(p.proc.decode(o1.sequences, skip_special_tokens=True),
                                                   o1.alignment_logits, i1["attention_mask"], language="ko",
                                                   audio_chunk_index=x1)
                res["pairs"] += 1
                res["exact"] += int(st == bt[k])
                sc = score_text(st, bt[k])
                res["cer_sum_err"] += sc["errors"]
                res["cer_sum_ref"] += sc["ref_chars"]
                res["empty_single"] += int(not st)
                res["empty_batch"] += int(not bt[k])
                if st == bt[k]:
                    for w1, w2 in zip(sal[0]["chunks"], bal[k]["chunks"]):
                        res["start_diff_ms"].append(abs(w1["timestamp"][0] - w2["timestamp"][0]) * 1000)
        d = res["start_diff_ms"]
        out["+".join(map(str, pat))] = {
            "pairs": res["pairs"], "exact_match_pct": round(100 * res["exact"] / max(res["pairs"], 1), 1),
            "cer_batch_vs_single_pct": round(100 * res["cer_sum_err"] / max(res["cer_sum_ref"], 1), 2),
            "empty_single": res["empty_single"], "empty_batch": res["empty_batch"],
            "word_start_diff_ms": {"median": round(float(np.median(d)), 1) if d else None,
                                   "p95": round(float(np.percentile(d, 95)), 1) if d else None, "n": len(d)},
            "time_batch_s": round(res["t_batch"], 2), "time_single_sum_s": round(res["t_single"], 2),
            "peak_batch_gb": round(res["peak_batch_gb"], 2), "peak_single_gb": round(res["peak_single_gb"], 2),
            "padding_ratio_mean": round(float(np.mean(res["padding"])), 3) if res["padding"] else None}
    return out


def frame_speaker(P, a_ms, b_ms, min_prob=0.5):
    f0, f1 = int(a_ms // FRAME_MS), max(int(a_ms // FRAME_MS) + 1, int(-(-b_ms // FRAME_MS)))
    seg = P[f0:f1]
    if not len(seg):
        return None
    m = seg.mean(0)
    k = int(m.argmax())
    return k if m[k] >= min_prob else None


def section_d(p, wav, cfgs, max_finals) -> dict:
    out = {}
    agg = {"words": 0, "start_diff": [], "end_diff": [], "spk_same": 0, "spk_n": 0, "fail_ctc": 0, "fail_full": 0,
           "t_ctc": 0.0, "t_full": 0.0, "finals": 0, "worker_ok_ctc": 0, "worker_ok_full": 0}
    for c in cfgs:
        P = np.load(os.path.join(ROOT, c["diar_probs"]))
        fins = [f for f in session_finals(c["session"]) if len((f.get("text") or "").split()) >= 3][:max_finals]
        for f in fins:
            audio = wav[c["name"]][f["start_ms"] * SR // 1000:f["end_ms"] * SR // 1000]
            inp, idx = p.inputs([audio])
            res = {}
            for name, kw in (("ctc", {"return_word_timestamp_logits": True}), ("full", {"return_alignment_logits": True})):
                o, dt = p.gen(inp, **kw)
                agg["t_" + name] += dt
                text = " ".join(p.texts(o.sequences, idx))
                al = p.proc.align_word_timestamps(p.proc.decode(o.sequences, skip_special_tokens=True),
                                                  o.alignment_logits, inp["attention_mask"], language="ko",
                                                  audio_chunk_index=idx)
                if al[0].get("alignment_error") or al[0].get("unaligned_words"):
                    agg["fail_" + name] += 1
                words = token_times(text, al[0]["chunks"])
                agg["worker_ok_" + name] += int(words is not None)
                res[name] = (text, words)
            agg["finals"] += 1
            (t1, w1), (t2, w2) = res["ctc"], res["full"]
            if t1 != t2 or w1 is None or w2 is None:
                continue
            for a, b in zip(w1, w2):
                if None in (a[1], a[2], b[1], b[2]):
                    continue
                agg["words"] += 1
                agg["start_diff"].append(abs(a[1] - b[1]))
                agg["end_diff"].append(abs(a[2] - b[2]))
                s1 = frame_speaker(P, f["start_ms"] + a[1], f["start_ms"] + a[2])
                s2 = frame_speaker(P, f["start_ms"] + b[1], f["start_ms"] + b[2])
                agg["spk_n"] += 1
                agg["spk_same"] += int(s1 == s2)
    q = lambda v: {"median": round(float(np.median(v)), 1), "p90": round(float(np.percentile(v, 90)), 1),  # noqa: E731
                   "max": round(float(np.max(v)), 1)} if v else None
    out = {"finals": agg["finals"], "words_compared": agg["words"], "start_diff_ms": q(agg["start_diff"]),
           "end_diff_ms": q(agg["end_diff"]),
           "speaker_same_pct": round(100 * agg["spk_same"] / max(agg["spk_n"], 1), 2),
           "alignment_failures": {"ctc_80ms": agg["fail_ctc"], "full_10ms": agg["fail_full"]},
           "worker_words_timed": {"ctc_80ms": agg["worker_ok_ctc"], "full_10ms": agg["worker_ok_full"]},
           "time_s": {"ctc_80ms": round(agg["t_ctc"], 2), "full_10ms": round(agg["t_full"], 2)}}
    return out


def md(r) -> str:
    L = [f"transformers {r['transformers']}, torch {r['torch']}, model revision {r['model_revision']}", "",
         "## A 출력 객체", "", "| 입력 | 오디오 s | 행 | 조건 | 출력 | 필드 | 점수 단계=토큰 | argmax=토큰 | 생성 토큰 | 텍스트 일치 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, x in r["A"].items():
        for cond in ("plain", "scores", "alignment", "both"):
            c = x[cond]
            fields = ", ".join(c["output"].get("fields", {}).keys()) if "fields" in c["output"] else c["output"].get("shape")
            L.append(f"| {name} | {x['audio_s']} | {x['rows']} | {cond} | {c['output']['type']} | {fields} | "
                     f"{c.get('steps_match_tokens', c.get('scores', '-'))} | {c.get('argmax_is_token', '-')} | "
                     f"{c.get('generated_tokens', '-')} | {x['texts_agree']} |")
    b = r["B"]
    L += ["", "## B 단어 로그확률 (정상 vs 잘못 추가)", "", "| 분류 | 단어 수 | 평균 lp p10 / 중앙 / p90 | 최저 lp p10 / 중앙 / p90 |",
          "|---|---|---|---|"]
    for lab in ("ok", "inserted", "mixed"):
        s = b[lab]
        L.append(f"| {lab} | {s['n']} | {s['mean_lp']['p10']} / {s['mean_lp']['median']} / {s['mean_lp']['p90']} | "
                 f"{s['min_lp']['p10']} / {s['min_lp']['median']} / {s['min_lp']['p90']} |")
    L.append(f"\nAUC(정상 평균 lp > 추가 평균 lp) = {b.get('auc_ok_above_inserted_mean_lp')}")
    L += ["", "## C 배치 vs 단건", "", "| 묶음 | 쌍 | 완전 일치 % | 배치↔단건 CER % | 빈 출력 단건/배치 | 단어 시작 차 중앙/p95 ms | "
          "배치 s | 단건 합 s | peak GB 배치/단건 | 패딩 비율 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in r["C"].items():
        d = c["word_start_diff_ms"]
        L.append(f"| {k} | {c['pairs']} | {c['exact_match_pct']} | {c['cer_batch_vs_single_pct']} | "
                 f"{c['empty_single']}/{c['empty_batch']} | {d['median']}/{d['p95']} | {c['time_batch_s']} | "
                 f"{c['time_single_sum_s']} | {c['peak_batch_gb']}/{c['peak_single_gb']} | {c['padding_ratio_mean']} |")
    d = r["D"]
    L += ["", "## D 단어 시각: CTC 80 ms vs 경계 보정 10 ms", "", json.dumps(d, ensure_ascii=False)]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cfg", default=os.path.join(ROOT, "results", "missing_analysis", "config.json"))
    ap.add_argument("--max-finals", type=int, default=250)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.cfg) as f:
        cfgs = json.load(f)
    wav = {}
    for c in cfgs:
        x, sr = sf.read(os.path.join(ROOT, c["wav"]), dtype="float32")
        assert sr == SR
        wav[c["name"]] = x if x.ndim == 1 else x.mean(1)
    p = Probe()
    r = {"transformers": transformers.__version__, "torch": torch.__version__, "model_revision": model_revision(),
         "device": str(next(p.model.parameters()).device), "dtype": str(p.model.dtype)}
    r["A"] = section_a(p, wav, cfgs)
    words, r["B"] = section_b(p, wav, cfgs, a.max_finals)
    r["C"] = section_c(p, wav, cfgs)
    r["D"] = section_d(p, wav, cfgs, min(a.max_finals, 120))
    r["peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    with open(os.path.join(a.out, "probe.json"), "w") as f:
        json.dump(r, f, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "words.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video", "start_ms", "word", "mean_lp", "min_lp", "label"])
        w.writeheader()
        w.writerows(words)
    with open(os.path.join(a.out, "probe.md"), "w") as f:
        f.write(md(r))
    print(md(r))


if __name__ == "__main__":
    main()
