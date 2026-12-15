#!/usr/bin/env bash
# Qwen3-ASR streaming, two ways of producing the FINAL text (see engines/qwen.py):
#   prefix (default) -> results/<model>/stream_*            final continues the last partial
#   full             -> results/<model>/stream_full_*       final = fresh decode of the whole utterance
# Usage: scripts/run_qwen_variants.sh [qwen|qwen_ko] [prefix full]      (default: qwen, both variants)
B="$(cd "$(dirname "$0")/.." && pwd)"; cd "$B"
M="${1:-qwen}"; shift || true; VARIANTS="${*:-prefix full}"
SB="envs/gateway/bin/python bench/stream_bench.py --model $M"
scripts/svc.sh stop nemotron qwen whisper voxtral vibevoice cohere qwen_ko nemotron_nemo > /dev/null
for v in $VARIANTS; do
  pre=""; [ "$v" = full ] && pre="full_"
  QWEN_FINAL=$v scripts/svc.sh start "$M"
  $SB --mode accuracy ${pre:+--tag ${pre}accuracy} > "results/$M/stream_${pre}accuracy.log" 2>&1; tail -1 "results/$M/stream_${pre}accuracy.log" | cut -c1-200
  for c in 1 2 4 8 16 32; do
    $SB --mode latency --conc $c ${pre:+--tag ${pre}latency_c$c} > "results/$M/stream_${pre}latency_c$c.log" 2>&1
    echo "c=$c $(tail -1 "results/$M/stream_${pre}latency_c$c.log" | cut -c1-160)"
  done
  scripts/svc.sh stop "$M"
done
