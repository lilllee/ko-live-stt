#!/usr/bin/env bash
# Full benchmark of one or more models, one model on the GPU at a time (so memory numbers are per model).
#   scripts/run_bench.sh nemotron qwen whisper voxtral vibevoice cohere qwen_ko nemotron_nemo
# Per model: offline (226 files) -> start worker -> streaming accuracy (226 files, det) -> real-time latency at
# 1/2/4/8/16/32 concurrent streams -> stop worker. Everything lands in results/<model>/.
B="$(cd "$(dirname "$0")/.." && pwd)"; cd "$B"
CONC="${CONC:-1 2 4 8 16 32}"
for m in "$@"; do
  echo "=================== $m  $(date +%H:%M:%S)"; mkdir -p "results/$m"
  scripts/svc.sh stop nemotron qwen whisper voxtral vibevoice cohere qwen_ko nemotron_nemo > /dev/null
  venv() { case "$1" in qwen_ko) echo qwen;; nemotron_nemo) echo nemo;; *) echo "$1";; esac; }
  CUDA_HOME=/usr/local/cuda "envs/$(venv $m)/bin/python" bench/offline_bench.py --model "$m" > "results/$m/offline.log" 2>&1 || { echo "offline FAILED"; tail -5 "results/$m/offline.log"; continue; }
  tail -1 "results/$m/offline.log" | cut -c1-400
  scripts/svc.sh start "$m" || continue
  envs/gateway/bin/python bench/stream_bench.py --model "$m" --mode accuracy > "results/$m/stream_accuracy.log" 2>&1; tail -1 "results/$m/stream_accuracy.log" | cut -c1-300
  for c in $CONC; do
    envs/gateway/bin/python bench/stream_bench.py --model "$m" --mode latency --conc "$c" > "results/$m/stream_latency_c$c.log" 2>&1
    echo "c=$c $(tail -1 "results/$m/stream_latency_c$c.log" | cut -c1-200)"
  done
  scripts/svc.sh stop "$m"
done
echo "=================== done $(date +%H:%M:%S)"
