"""Score the speaker-split A/B (gateway STT_SPEAKER_SPLIT=retx|words) on the three subtitled YouTube clips.

  envs/gateway/bin/python scripts/speaker_split_ab.py retx words

Reads results/diar_compare/ab_<mode>/<clip>.json (scripts/stream_client.py --model cohere --diar output, one per clip)
and writes results/diar_compare/ab_scores.json: CER (scripts/sub_cer.py), share of two-speaker subtitle cues split into
two speakers and of the other cues wrongly split (scripts/diar_score.py turn_check), extra ASR calls, final -> label and
speech end -> label (per-utterance sums) percentiles, per clip and pooled. Media and results stay local (gitignored)."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from scripts.stream_client import pct  # noqa: E402
from scripts.sub_cer import hyp_from_session, parse_subs, score_text  # noqa: E402
from scripts.diar_score import cues_from_subs, segments_from_utterances, turn_check  # noqa: E402
from server.mvp.store import SessionStore  # noqa: E402

CLIPS = [("lz", "lz_0-600", "lzCxkawSrFc", 0, 600), ("l7", "l7_600-1200", "l7NZnWHh-Fg", 600, 1200),
         ("yeai", "yeai_600-1200", "yeai9c2AARc", 600, 1200)]
store = SessionStore("results/sessions")
out = {}
for mode in sys.argv[1:]:
    rows, pooled = {}, {"f2l": [], "e2l": [], "e2f": [], "calls": 0, "errors": 0, "chars": 0, "dia": [0, 0], "sing": [0, 0]}
    for name, clip, vid, a, b in CLIPS:
        r = json.load(open(f"results/diar_compare/ab_{mode}/{clip}.json"))
        sid = r["session"]
        vtt = f"eval_media/youtube/{vid}.ko.vtt"
        ref = " ".join(c["text"] for c in parse_subs(open(vtt, encoding="utf-8-sig").read(), a, b))
        cer = score_text(ref, hyp_from_session("results/sessions", sid))
        utts = store.utterances(sid)
        tc = turn_check(cues_from_subs(vtt, a, b), segments_from_utterances(utts))
        pairs = r["label_pairs"]
        f2l = [p["final_to_label_ms"] for p in pairs]; e2l = [p["speech_end_to_label_ms"] for p in pairs]
        e2f = [p["speech_end_to_final_ms"] for p in pairs]
        rows[name] = {"cer": cer["cer"], "errors": cer["errors"], "ref_chars": cer["ref_chars"],
                      "dialogue_split": tc["dialogue_split"], "single_split": tc["single_split"],
                      "dialogue_cues": tc["dialogue_cues"], "single_cues": tc["single_cues"],
                      "speakers": len({u["speaker"] for u in utts if u.get("speaker")}),
                      "finals": r["n_original_finals"], "revise": r["n_revise"], "label_split": r["label_split"],
                      "extra_asr_calls": r["extra_asr_calls"], "labels_paired": len(pairs),
                      "final_to_label": {"p50": pct(f2l, .5), "p95": pct(f2l, .95)},
                      "speech_end_to_label": {"p50": pct(e2l, .5), "p95": pct(e2l, .95)},
                      "speech_end_to_final": {"p50": pct(e2f, .5), "p95": pct(e2f, .95)},
                      "reconnects": r["reconnects"], "session": sid}
        pooled["f2l"] += f2l; pooled["e2l"] += e2l; pooled["e2f"] += e2f; pooled["calls"] += r["extra_asr_calls"]
        pooled["errors"] += cer["errors"]; pooled["chars"] += cer["ref_chars"]
        pooled["dia"][0] += round(tc["dialogue_split"] * tc["dialogue_cues"] / 100); pooled["dia"][1] += tc["dialogue_cues"]
        pooled["sing"][0] += round(tc["single_split"] * tc["single_cues"] / 100); pooled["sing"][1] += tc["single_cues"]
    rows["전체"] = {"cer": round(100 * pooled["errors"] / pooled["chars"], 2),
                  "dialogue_split": round(100 * pooled["dia"][0] / pooled["dia"][1], 1),
                  "single_split": round(100 * pooled["sing"][0] / pooled["sing"][1], 1),
                  "extra_asr_calls": pooled["calls"],
                  "final_to_label": {"p50": pct(pooled["f2l"], .5), "p95": pct(pooled["f2l"], .95)},
                  "speech_end_to_label": {"p50": pct(pooled["e2l"], .5), "p95": pct(pooled["e2l"], .95)},
                  "speech_end_to_final": {"p50": pct(pooled["e2f"], .5), "p95": pct(pooled["e2f"], .95)}}
    out[mode] = rows
json.dump(out, open("results/diar_compare/ab_scores.json", "w"), ensure_ascii=False, indent=1)
for mode, rows in out.items():
    print(f"== {mode}")
    for n, x in rows.items():
        print(f"  {n:5} CER {x['cer']:6} | 분할 {x['dialogue_split']:5} 오분할 {x['single_split']:5} | ASR추가 {x['extra_asr_calls']:4} | "
              f"확정→라벨 {x['final_to_label']['p50']}/{x['final_to_label']['p95']} | 말끝→라벨 {x['speech_end_to_label']['p50']}/{x['speech_end_to_label']['p95']}"
              + (f" | 화자 {x['speakers']} 발화 {x['finals']} revise {x['revise']} {x['label_split']} 재연결 {x['reconnects']}" if n != "전체" else ""))
