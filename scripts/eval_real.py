"""Score models and post-processing variants on the real-speech set built by build_real_eval.py.

Variants
  <model>             plain transcription through the gateway (/api/transcribe, gate off, guards on)
  fusion:<a>+<b>      the LAN LLM sees both hypotheses of the same audio and writes the most plausible one
                      (it may only use words present in either hypothesis)
  cleanup:<model>     the LAN LLM's "cleanup" task (spacing/punctuation only) applied to <model>'s text

CER = common.textnorm (norm_nospace = "공백 제외", the repo's headline number; norm = spaces kept).
usage: eval_real.py <eval.jsonl> <out_dir> <variant> [<variant> ...]
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.textnorm import aggregate, score  # noqa: E402

LLM_URL = os.environ.get("STT_LLM_URL", "http://127.0.0.1:8000/v1").rstrip("/")
FUSION_PROMPT = (
    "같은 한국어 음성을 두 음성 인식 모델이 받아 적은 결과 A와 B가 있습니다. 실제로 말한 문장으로 가장 그럴듯한 것을 한 줄로 쓰세요. "
    "A와 B 중 하나를 고르거나 단어 단위로 섞을 수 있지만, A와 B 어디에도 없는 단어를 새로 만들지 마세요. "
    "숫자 표기와 띄어쓰기는 자연스러운 한국어로 쓰세요. 설명 없이 결과 문장만 출력하세요.")
CLEAN_PROMPT = (
    "아래는 한국어 음성 인식(STT) 결과입니다. 내용과 말의 순서는 그대로 두고 띄어쓰기와 구두점만 고치세요. "
    "단어를 의미가 다른 단어로 바꾸지 마세요. 문장을 추가하거나 요약하지 말고, 고친 본문만 출력하세요.")


def tx(model, x, terms=""):
    q = f"model={model}&gate=0" + (f"&terms={urllib.request.quote(terms)}" if terms else "")
    req = urllib.request.Request(f"http://127.0.0.1:8003/api/transcribe?{q}",
                                 data=(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes(), method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=300).read()).get("text", "")


_model_name = None


def llm(system, user):
    global _model_name
    if _model_name is None:
        _model_name = json.loads(urllib.request.urlopen(f"{LLM_URL}/models", timeout=10).read())["data"][0]["id"]
    body = json.dumps({"model": _model_name, "temperature": 0, "max_tokens": 512,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"{LLM_URL}/chat/completions", data=body, headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(req, timeout=180).read())
    return (j["choices"][0]["message"].get("content") or "").strip()


def main():
    src, out_dir, variants = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(out_dir, exist_ok=True)
    items = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    cache = {}                                    # (model, item index) -> text, shared between variants
    rows, per_variant = [], {v: [] for v in variants}
    lat = {v: [] for v in variants}
    for i, it in enumerate(items):
        gap = np.zeros(int(0.25 * 16000), np.float32)
        parts = []
        for f in it["files"]:
            x, _ = sf.read(os.path.join(ROOT, f), dtype="float32")
            parts += [x, gap]
        audio = np.concatenate(parts[:-1])

        def plain(m):
            if (m, i) not in cache:
                cache[(m, i)] = tx(m, audio)
            return cache[(m, i)]
        row = {"line": it["line"], "ref": it["ref"], "files": it["files"], "hyp": {}}
        for v in variants:
            t0 = time.perf_counter()
            if v.startswith("fusion:"):
                a, b = v.split(":", 1)[1].split("+")
                ha, hb = plain(a), plain(b)
                hyp = llm(FUSION_PROMPT, f"A: {ha}\nB: {hb}") if (ha or hb) else ""
            elif v.startswith("cleanup:"):
                h = plain(v.split(":", 1)[1])
                hyp = llm(CLEAN_PROMPT, h) if h else ""
            else:
                hyp = plain(v)
            lat[v].append(time.perf_counter() - t0)
            row["hyp"][v] = hyp
            per_variant[v].append(score(it["ref"], hyp))
        rows.append(row)
        print(f"[{i + 1}/{len(items)}] {it['ref']}", flush=True)
        for v in variants:
            e, n = per_variant[v][-1]["norm_nospace"]
            print(f"    {v:28s} {100 * e / max(n, 1):5.1f}%  {row['hyp'][v]}", flush=True)

    summary = {v: {**aggregate(per_variant[v]), "n_items": len(items)} for v in variants}
    with open(os.path.join(out_dir, "per_item.jsonl"), "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n| variant | CER 공백 제외 | CER 공백 포함(norm) | raw |")
    print("|---|---:|---:|---:|")
    for v in sorted(variants, key=lambda v: summary[v]["norm_nospace"]):
        s = summary[v]
        print(f"| {v} | {s['norm_nospace']:.2f}% | {s['norm']:.2f}% | {s['raw']:.2f}% |")


if __name__ == "__main__":
    main()
