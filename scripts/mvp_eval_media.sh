#!/usr/bin/env bash
# Diarization + latency evaluation of the MVP pipeline on multi-speaker media (e.g. YouTube talk shows).
#   scripts/mvp_eval_media.sh [folder=eval_media/youtube] [speed=1]
# For every audio/video file in the folder: 16 kHz WAV -> offline reference labels -> live stream through the
# gateway (diar on, real time x speed) -> diar_eval. Results: results/mvp_eval/<name>.*.json and REPORT_media.md.
# Needs: gateway, qwen_ko and diar running (scripts/svc.sh status). Media stays local (eval_media/ is gitignored).
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=${1:-eval_media/youtube}; SPEED=${2:-1}; OUT=results/mvp_eval; mkdir -p "$OUT" eval_media/wav16k
shopt -s nullglob
files=("$DIR"/*)
[ ${#files[@]} -gt 0 ] || { echo "no media in $DIR"; exit 1; }
for f in "${files[@]}"; do
  n=$(basename "${f%.*}"); w=eval_media/wav16k/$n.wav
  echo "== $n"
  [ -f "$w" ] || envs/gateway/bin/python scripts/to_wav16k.py "$f" "$w"
  [ -f "$OUT/$n.ref.json" ] || envs/nemo/bin/python scripts/diar_offline_ref.py "$w" "$OUT/$n.ref.json" 2>/dev/null | tail -1
  envs/gateway/bin/python scripts/stream_client.py "$w" --diar --source mic --speed "$SPEED" > "$OUT/$n.stream.json"
  sid=$(envs/gateway/bin/python -c "import json,sys;print(json.load(open(sys.argv[1]))['session'])" "$OUT/$n.stream.json")
  envs/gateway/bin/python scripts/diar_eval.py "$sid" "$OUT/$n.ref.json" --out "$OUT/$n.eval.json" > /dev/null
done
envs/gateway/bin/python - "$OUT" "${files[@]}" <<'PY'
import json, os, sys
out, files = sys.argv[1], sys.argv[2:]
rows = ["| 파일 | 길이(s) | 기준 화자 수 | 발화 | 라벨 일치율 | 섞인 채 남은 발화 | 라벨 지연 p50/p95 (ms) | 말끝→텍스트 p50/p95 (ms) |",
        "|---|---|---|---|---|---|---|---|"]
for f in files:
    n = os.path.splitext(os.path.basename(f))[0]
    e = json.load(open(f"{out}/{n}.eval.json")); s = json.load(open(f"{out}/{n}.stream.json"))
    ref = json.load(open(f"{out}/{n}.ref.json"))
    rows.append(f"| {n} | {s['audio_s']} | {len({r['speaker'] for r in ref})} | {e['n_utterances']} | {e['label_accuracy']} | "
                f"{e['mixed_utterances']} | {e['label_delay_ms']['p50']}/{e['label_delay_ms']['p95']} | "
                f"{e['speech_end_to_final_ms']['p50']}/{e['speech_end_to_final_ms']['p95']} |")
open(f"{out}/REPORT_media.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
PY
