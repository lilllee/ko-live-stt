#!/usr/bin/env bash
# Start / stop / status of the STT workers and the gateway. PIDs are kept in run/*.pid.
#   scripts/svc.sh start nemotron qwen ...   (or: start all)      scripts/svc.sh stop all      scripts/svc.sh status
B="$(cd "$(dirname "$0")/.." && pwd)"; cd "$B"; mkdir -p run logs
ALL="nemotron qwen whisper voxtral vibevoice cohere qwen_ko nemotron_nemo diar"
port() { case "$1" in nemotron) echo 8110;; qwen) echo 8111;; whisper) echo 8112;; voxtral) echo 8113;; vibevoice) echo 8114;; cohere) echo 8115;; qwen_ko) echo 8116;; nemotron_nemo) echo 8117;; diar) echo 8118;; cloud_dg) echo 8120;; cloud_aai) echo 8121;; gateway) echo "${GATEWAY_PORT:-8003}";; esac; }
venv() { case "$1" in qwen_ko) echo qwen;; nemotron_nemo) echo nemo;; *) echo "$1";; esac; }
alive() { [ -f "run/$1.pid" ] && kill -0 "$(cat run/$1.pid)" 2>/dev/null; }
start_one() {
  local n="$1"; alive "$n" && { echo "$n already running"; return; }
  if [ "$n" = gateway ]; then
    setsid nohup envs/gateway/bin/python server/gateway.py --port "$(port gateway)" > logs/gateway.log 2>&1 < /dev/null &
  elif [ "$n" = cloud_dg ] || [ "$n" = cloud_aai ]; then   # phase-4 web test: audio leaves the machine; needs STT_CLOUD_TEST=1
    STT_CLOUD_TEST=1 setsid nohup envs/gateway/bin/python server/cloud_worker.py --model "$n" > "logs/worker_$n.log" 2>&1 < /dev/null &
  elif [ "$n" = diar ]; then
    CUDA_HOME=/usr/local/cuda setsid nohup envs/diar/bin/python server/diar_worker.py --port 8118 > logs/worker_diar.log 2>&1 < /dev/null &
  else
    QWEN_FINAL="${QWEN_FINAL:-full}" CUDA_HOME=/usr/local/cuda setsid nohup "envs/$(venv $n)/bin/python" server/worker.py --model "$n" > "logs/worker_$n.log" 2>&1 < /dev/null &
  fi
  echo $! > "run/$n.pid"
  for i in $(seq 300); do
    curl -sf -m 2 "http://127.0.0.1:$(port $n)/info" > /dev/null && { echo "$n up on 127.0.0.1:$(port $n)"; return; }
    alive "$n" || { echo "$n FAILED, see logs"; return 1; }; sleep 2
  done; echo "$n did not come up in 10 min"; return 1
}
stop_one() { alive "$1" && { kill "$(cat run/$1.pid)"; for i in $(seq 20); do alive "$1" || break; sleep 0.5; done; alive "$1" && kill -9 "$(cat run/$1.pid)"; echo "$1 stopped"; }; rm -f "run/$1.pid"; }
cmd="$1"; shift || true; names="$*"; [ "$names" = all ] && names="$ALL gateway"
case "$cmd" in
  start) for n in $names; do start_one "$n"; done;;
  stop) for n in $names; do stop_one "$n"; done;;
  status) for n in $ALL cloud_dg cloud_aai gateway; do alive "$n" && echo "$n running (pid $(cat run/$n.pid), port $(port $n))" || echo "$n stopped"; done;;
  *) echo "usage: svc.sh start|stop|status [names|all]";;
esac
