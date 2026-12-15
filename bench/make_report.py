"""Collects results/<model>/*_summary.json into results/summary.json and results/REPORT.md (measured values only)."""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.registry import MODELS

R = os.path.join(ROOT, "results")
CONC = [1, 2, 4, 8, 16, 32]


def load(m, name):
    p = os.path.join(R, m, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, nd=1, unit=""):
    return "–" if x is None else (f"{x:.{nd}f}{unit}")


def d(dist, key, nd=0):
    return "–" if not dist else f(dist.get(key), nd)


# (row key, model, title suffix, file tag prefix). Qwen has two ways of producing the final text (engines/qwen.py).
ROWS = []
for m in MODELS:
    if m in ("qwen", "qwen_ko"):
        ROWS += [(m, m, " (final=partial 이어쓰기)", ""), (m + "_full", m, " (final=전체 재디코딩)", "full_")]
    else:
        ROWS.append((m, m, "", ""))
data = {}
for key, m, suffix, pre in ROWS:
    off, acc = load(m, "offline_summary.json"), load(m, f"stream_{pre}accuracy_summary.json")
    lat = {c: load(m, f"stream_{pre}latency_c{c}_summary.json") for c in CONC}
    if (off and not pre) or acc or any(lat.values()):
        data[key] = {"title": MODELS[m]["title"] + suffix, "model": m, "offline": off, "offline_row": not pre,
                     "stream_accuracy": acc, "latency": {c: v for c, v in lat.items() if v}}
json.dump(data, open(os.path.join(R, "summary.json"), "w"), ensure_ascii=False, indent=1)

L = ["# 한국어 Realtime STT 벤치마크 — DGX Spark (GB10)", "",
     "모든 수치는 이 장비에서 실제로 측정한 값입니다. 테스트셋: FLEURS ko_kr dev 226문장. 재현 방법은 `README.md` 참고.", ""]
L += ["## 1. 오프라인 인식 (발화 전체를 한 번에 입력)", "",
      "| 모델 | Raw CER | Normalized CER | 공백 제외 CER | 구두점만 제거 CER | RTF | 실시간 배속 | 문장당 추론 p50 / p95 / p99 (ms) |",
      "|---|---:|---:|---:|---:|---:|---:|---:|"]
for m, v in data.items():
    o = v["offline"]
    if not o or not v["offline_row"]:
        continue
    c, t = o["cer_pct"], o["infer_ms_per_utt"]
    L.append(f"| {MODELS[v['model']]['title']} | {c['raw']:.2f}% | {c['norm']:.2f}% | {c['norm_nospace']:.2f}% | {c['nopunct']:.2f}% | {o['rtf']:.4f} | {o['speed_x_realtime']:.0f}x | {t['p50']:.0f} / {t['p95']:.0f} / {t['p99']:.0f} |")
L += ["", "## 2. 스트리밍 인식 정확도 (WebSocket 서버 경유, 226문장)", "",
      "| 모델 | 스트리밍 방식 | Raw CER | Normalized CER | 공백 제외 CER | 오프라인 대비 (공백 제외) |", "|---|---|---:|---:|---:|---:|"]
for m, v in data.items():
    a, o = v["stream_accuracy"], v["offline"]
    if not a:
        continue
    kind = "네이티브" if v["model"] in ("nemotron", "nemotron_nemo", "voxtral", "vibevoice") else "유사(재인식)"
    c = a["cer_pct"]
    delta = "–" if not o else f"{c['norm_nospace'] - o['cer_pct']['norm_nospace']:+.2f}%p"
    L.append(f"| {v['title']} | {kind} | {c['raw']:.2f}% | {c['norm']:.2f}% | {c['norm_nospace']:.2f}% | {delta} |")
L += ["", "## 3. 실시간 지연시간 — 스트림 1개 (실시간 속도로 전송)", "",
      "| 모델 | 첫 partial p50 / p95 / p99 (ms) | 발화 종료→final p50 / p95 / p99 (ms) | 텍스트 지연 p50 / p95 / p99 (ms) | 스트림당 연산 RTF |",
      "|---|---:|---:|---:|---:|"]
for m, v in data.items():
    s = v["latency"].get(1)
    if not s:
        continue
    L.append(f"| {v['title']} | {d(s['first_partial_ms'],'p50')} / {d(s['first_partial_ms'],'p95')} / {d(s['first_partial_ms'],'p99')} | "
             f"{d(s['final_ms'],'p50')} / {d(s['final_ms'],'p95')} / {d(s['final_ms'],'p99')} | "
             f"{d(s['partial_lag_ms'],'p50')} / {d(s['partial_lag_ms'],'p95')} / {d(s['partial_lag_ms'],'p99')} | {s['compute_rtf_per_stream']:.3f} |")
L += ["", "## 4. 동시 스트림 (실시간 속도, 스트림마다 연결 1개)", "",
      "셀 = 발화 종료→final p95 (ms) / 텍스트 지연 p95 (ms) / final이 1초 안에 온 스트림 비율", "",
      "| 모델 | " + " | ".join(f"{c}개" for c in CONC) + " |", "|---|" + "---:|" * len(CONC)]
for m, v in data.items():
    cells = []
    for c in CONC:
        s = v["latency"].get(c)
        cells.append("–" if not s else f"{d(s['final_ms'],'p95')} / {d(s['partial_lag_ms'],'p95')} / {s.get('streams_final_within_1s_pct', 0):.0f}%")
    L.append(f"| {v['title']} | " + " | ".join(cells) + " |")
L += ["", "## 5. 메모리 (모델 하나만 올린 상태)", "",
      "| 모델 | torch 최대 할당 (오프라인) | torch 예약 | 프로세스 RSS | nvidia-smi 프로세스 | 시스템 사용량 증가 | 32스트림 시 torch 최대 할당 |",
      "|---|---:|---:|---:|---:|---:|---:|"]
for m, v in data.items():
    o = v["offline"]
    if not o or not v["offline_row"]:
        continue
    mm = o["memory"]; s32 = v["latency"].get(32)
    L.append(f"| {MODELS[v['model']]['title']} | {mm['torch_peak_allocated_gb']:.2f} GB | {mm['torch_reserved_gb']:.2f} GB | {mm['process_rss_gb']:.2f} GB | "
             f"{f(mm['nvidia_smi_process_gb'],2,' GB')} | {mm['system_used_delta_gb']:.2f} GB | {'–' if not s32 else f(s32['worker']['torch_peak_allocated_gb'],2,' GB')} |")
open(os.path.join(R, "REPORT.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
