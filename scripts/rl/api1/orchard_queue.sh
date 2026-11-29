#!/bin/bash
# api1 work queue on one Orchard advanced allocation (4 x H100). Starts one vLLM server per GPU (base Qwen3.8-27B,
# runtime LoRA), then runs the job files dropped into $QD/todo, in name order: each is moved to $QD/run, SOURCED in
# this shell (it sees PY TPY VENV MODEL REPO H HS CODE QD, the array SERVERS, and the functions start_servers DEV... /
# stop_servers / server_list), and moved to $QD/done/<name>.rc<rc>; its output goes to $QD/logs/<name>.log. A job file
# must not call exit (use return). Never edit a file in run/: drop a new one in todo/. A watchdog kills the running job
# if a server dies while servers are meant to be up. The queue ends after IDLE_MIN minutes empty, or when $QD/STOP
# exists.
#   sbatch -p advanced --qos=adv_4gpu_qos -A ccm --gres=gpu:4 -c 64 --mem=480G -t 24:00:00 \
#     -o $HOME/api1/queue/logs/queue_%j.out --wrap "bash $HOME/api1/repo_<commit>/scripts/rl/api1/orchard_queue.sh"
set -uo pipefail
B=/project/community/wxu2
REPO=${REPO:-$(cd "$(dirname "$0")/../../.." && pwd)}
QD=${QD:-$HOME/api1/queue}
VENV=$B/rl/envs/vllm; PY=$B/rl/envs/sim/bin/python; TPY=$B/rl/envs/train/bin/python
MODEL=$B/rl/hf/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
HS=$HOME/rl/harness; CODE=$HS/dataxp_code_v3
H=${HARNESS:-$HOME/api1/harness/dataxp_policy_eval_v3ra.py}
C=$B/rl/cache
export HF_HOME=$B/rl/hf HF_HUB_CACHE=$B/rl/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export TMPDIR=$C/tmp XDG_CACHE_HOME=$C/xdg TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export CUDA_CACHE_PATH=$C/nv VLLM_CACHE_ROOT=$C/vllm FLASHINFER_WORKSPACE_BASE=$C/flashinfer
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
export DATAXP_SPELLING=multitool DX_ORIG_SCRIPTS=$HS/scripts
mkdir -p $QD/todo $QD/run $QD/done $QD/logs $TMPDIR $C/xdg
for f in "$VENV/bin/vllm" "$PY" "$MODEL/config.json" "$H" "$CODE/dataxp/domain.py" "$REPO/llm_finetune/rl_dataxp/api1.py"; do
  [ -e "$f" ] || { echo "ABORT: missing $f"; exit 2; }
done
echo "=== $(date '+%F %T %Z') host=$(hostname) job=${SLURM_JOB_ID:-none} repo=$REPO ($(cat $REPO/GIT_COMMIT 2>/dev/null)) harness $(sha1sum < $H | cut -c1-12)"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=, read -r -a DEVS <<< "$CUDA_VISIBLE_DEVICES"
else NG=$(nvidia-smi -L | wc -l); DEVS=(); for i in $(seq 0 $((NG-1))); do DEVS+=("$i"); done; fi
export CUDA_VISIBLE_DEVICES=
SERVERS=(); SPIDS=(); SLOGS=(); UP=0; WD=

start_servers() {         # start_servers DEV ...: one server per device; waits until all answer
  local d port
  for d in "$@"; do
    port=$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    local log=$QD/logs/vllm_${SLURM_JOB_ID:-x}_gpu$d.log
    CUDA_VISIBLE_DEVICES=${DEVS[$d]} setsid "$VENV/bin/vllm" serve "$MODEL" --served-model-name base --host 127.0.0.1 \
      --port "$port" --dtype bfloat16 --max-model-len "${MAX_MODEL_LEN:-131072}" --gpu-memory-utilization "${GPU_UTIL:-0.95}" \
      --max-num-seqs "${MAX_SEQS:-48}" --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
      --enable-lora --max-lora-rank 64 --max-loras 2 --max-cpu-loras 4 > "$log" 2>&1 &
    SPIDS+=($!); SLOGS+=("$log"); SERVERS+=("http://127.0.0.1:$port/v1")
  done
  local t0=$(date +%s) n k
  while :; do
    n=0
    for k in "${!SERVERS[@]}"; do
      kill -0 "${SPIDS[k]}" 2>/dev/null || { echo "server ${SERVERS[k]} exited"; tail -30 "${SLOGS[k]}"; return 7; }
      curl -sf "${SERVERS[k]}/models" >/dev/null 2>&1 && n=$((n+1))
    done
    [ $n -eq ${#SERVERS[@]} ] && break
    [ $(( $(date +%s) - t0 )) -lt 3600 ] || { echo "servers not ready"; return 7; }
    sleep 10
  done
  UP=1
  echo "=== $(date '+%T') ${#SERVERS[@]} server(s) ready after $(( $(date +%s) - t0 )) s: ${SERVERS[*]}"
}
stop_servers() {
  local p
  [ -n "${WD:-}" ] && kill "$WD" 2>/dev/null     # the job's watchdog: the servers are going down on purpose
  UP=0
  for p in "${SPIDS[@]:-}"; do [ -n "$p" ] && kill -TERM -- -"$p" 2>/dev/null; done
  sleep 15
  for p in "${SPIDS[@]:-}"; do [ -n "$p" ] && kill -KILL -- -"$p" 2>/dev/null; done
  SERVERS=(); SPIDS=(); SLOGS=()
  echo "=== $(date '+%T') servers stopped"
}
server_list() { echo "${SERVERS[*]}"; }
servers_ok() {
  local k
  [ $UP -eq 1 ] || return 0
  for k in "${!SPIDS[@]}"; do
    kill -0 "${SPIDS[k]}" 2>/dev/null || return 1
    grep -qE "EngineDeadError|engine core exited unexpectedly" "${SLOGS[k]}" 2>/dev/null && return 1
  done
  return 0
}
trap 'stop_servers' EXIT
trap 'stop_servers; exit 143' TERM

ALL=(); for k in "${!DEVS[@]}"; do ALL+=("$k"); done
# $QD/INIT_SERVERS (one line of device indices, e.g. "0 1"): the servers to start with (a training job wants 2)
[ -s "$QD/INIT_SERVERS" ] && read -r -a ALL < "$QD/INIT_SERVERS"
start_servers "${ALL[@]}" || exit 7
IDLE=0
while :; do
  [ -e "$QD/STOP" ] && { echo "=== STOP file"; break; }
  f=$(ls "$QD"/todo/*.sh 2>/dev/null | head -1)
  if [ -z "$f" ]; then
    IDLE=$((IDLE + 1)); [ $IDLE -ge "${IDLE_MIN:-120}" ] && { echo "=== queue idle ${IDLE_MIN:-120} min"; break; }
    sleep 60; continue
  fi
  IDLE=0
  b=$(basename "$f"); mv "$f" "$QD/run/$b"
  echo "=== $(date '+%F %T') start $b"
  # the job is sourced here; a watchdog beside it stops its rl_dataxp processes if a server dies meanwhile
  ( while sleep 30; do servers_ok || { echo "=== WATCHDOG $(date '+%T'): a server died"; pkill -TERM -u "$USER" -f "llm_finetune.rl_dataxp"; break; }; done ) &
  WD=$!
  source "$QD/run/$b" > "$QD/logs/$b.log" 2>&1
  rc=$?
  kill $WD 2>/dev/null
  mv "$QD/run/$b" "$QD/done/$b.rc$rc"
  echo "=== $(date '+%F %T') end $b rc=$rc"
  tail -3 "$QD/logs/$b.log"
done
echo "API1_QUEUE_DONE $(date '+%F %T %Z')"
