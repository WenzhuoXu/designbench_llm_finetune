#!/bin/bash
#SBATCH -p preempt
#SBATCH --requeue
#SBATCH -t 08:00:00
#SBATCH -N 1
#SBATCH -o /project/community/wxu2/dopt_b1_9b/lab27/logs/%x_%j.out
# lab27 step 1 (coordinator 12-10 10:25): one vLLM server (ROLE g27: Qwen3.8-27B base, TP2; ROLE cs3: merged_run3, TP1)
# and NSH client processes of lab27_collect.py. Units are claimed per file across all jobs, so any number of these jobs
# can run at once; a preempted (requeued) job resumes the checkpointed units. Submit with --export=ROLE=g27|cs3 and the
# matching --gres / -c / --mem.
set -uo pipefail
ROLE=${ROLE:?ROLE g27 or cs3}
W=/project/community/wxu2
R9=$W/dopt_b1_9b
L=$R9/lab27
OUT=$L/run
B=$W/dopt/solvers
H=$R9/harness
VPY=$W/envs/kshot/bin/python
POOL=$R9/pool_r3h_9b
STATES=$L/states_lab27.jsonl
M27=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
M9=$R9/merged_run3
mkdir -p $OUT $L/logs $OUT/checks
log() { echo "=== $(date '+%F %T') [lab27 $ROLE ${SLURM_JOB_ID:-} r${SLURM_RESTART_COUNT:-0}] $*" | tee -a $OUT/LOG.txt; }
[ -e $OUT/STOP ] && { log "STOP file present: not starting"; exit 0; }
case $ROLE in
  g27) MODEL=$M27; TP=2; MAX_SEQS=48; CONC=40; NSH=2; ACTOR_ID="Qwen/Qwen3.8-27B@1d4bf0f2"; CKPT="base (no adapter)"
       EXTRA="--ref-tokenizer $M9" ;;
  cs3) MODEL=$M9; TP=1; MAX_SEQS=64; CONC=50; NSH=2; EXTRA=""
       ACTOR_ID="Qwen/Qwen3.5-9B@c2022362+run3@072eadbc1d5d(merged)"
       CKPT="$M9 (merge of adapters/run3/final sha1 072eadbc1d5d)" ;;
  *) log "ABORT: unknown ROLE $ROLE"; exit 2 ;;
esac
[ -s $STATES ] || { log "ABORT: $STATES missing"; exit 2; }
[ "$(cat $H/COMMIT 2>/dev/null)" = 55159df ] || { log "ABORT: $H is not harness 55159df"; exit 3; }
(cd $L && md5sum -c --quiet MD5SUMS) >> $L/logs/inputs_${SLURM_JOB_ID:-x}.log 2>&1 || { log "ABORT: $L/MD5SUMS check failed"; exit 2; }

export DOPT_CODE=$H
source $B/env.sh
[ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H
HPY=$DOPT_PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT=$W/cache/vllm VLLM_NO_USAGE_STATS=1 XDG_CACHE_HOME=$W/cache/xdg
export TMPDIR=/tmp/lab27_${SLURM_JOB_ID:-$$}
mkdir -p $TMPDIR
cd $H
HOST=$(hostname)
for F in T3 T4; do
  if [ ! -f $OUT/checks/$HOST.$F.ok ]; then
    $HPY -m dopt.solver_check $W/dopt/data/families/v4/$F/train.jsonl --per source --n 1 \
      --out $OUT/checks/$HOST.$F.json > $OUT/checks/$HOST.$F.log 2>&1 \
      || { log "ABORT: $F solver check failed on $HOST"; exit 2; }
    touch $OUT/checks/$HOST.$F.ok
  fi
done

NG=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$NG" -ge $TP ] || { log "ABORT: $NG GPU(s) visible, TP $TP"; exit 7; }
NCPU=${SLURM_CPUS_ON_NODE:-$(nproc)}
SLOTS=$(( (NCPU - 4) / NSH )); [ $SLOTS -ge 1 ] || SLOTS=1
P=$($HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
VLOG=$L/logs/vllm_${ROLE}_${SLURM_JOB_ID:-x}_r${SLURM_RESTART_COUNT:-0}.log
( unset PYTHONPATH LD_LIBRARY_PATH NPY_DISABLE_CPU_FEATURES OPENBLAS_CORETYPE; export PATH=$(dirname $VPY):$PATH
  exec setsid $VPY -m vllm.entrypoints.openai.api_server \
    --model $MODEL --served-model-name base --host 127.0.0.1 --port $P --dtype bfloat16 --tensor-parallel-size $TP \
    --max-model-len 131072 --gpu-memory-utilization 0.90 --max-num-seqs $MAX_SEQS --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' ) > $VLOG 2>&1 &
SP=$!
CPS=()
cleanup() {
  for c in "${CPS[@]}"; do kill -TERM -- -$c 2>/dev/null; done; sleep 3
  for c in "${CPS[@]}"; do kill -KILL -- -$c 2>/dev/null; done
  kill -TERM -- -$SP 2>/dev/null; sleep 8; kill -KILL -- -$SP 2>/dev/null
}
trap cleanup EXIT
trap 'log "TERM: stopping (checkpointed units resume in the next run)"; exit 75' TERM INT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$P/v1/models" >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited"; tail -30 $VLOG; exit 7; }
  [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT: vLLM not ready in 1 h"; exit 7; }
  sleep 10
done
log "server ready on $HOST ($NG GPU, TP $TP, $(( $(date +%s) - T0 )) s); $NSH clients x $((CONC / NSH)) sessions, $SLOTS solve slots each"
for J in $(seq 0 $((NSH - 1))); do
  setsid $HPY $L/lab27_collect.py --states $STATES --pool $POOL --out $OUT --role $ROLE --base-url "http://127.0.0.1:$P/v1" \
    --tokenizer $MODEL $EXTRA --actor-id "$ACTOR_ID" --checkpoint "$CKPT" --conc $((CONC / NSH)) --solve-slots $SLOTS \
    >> $L/logs/client_${ROLE}_${SLURM_JOB_ID:-x}_r${SLURM_RESTART_COUNT:-0}_$J.log 2>&1 &
  CPS+=($!)
  sleep 20
done
while :; do
  n=0; for c in "${CPS[@]}"; do kill -0 $c 2>/dev/null && n=$((n + 1)); done
  [ $n -eq 0 ] && break
  sleep 30
done
log "clients ended ($(ls $OUT/done 2>/dev/null | grep -c "__${ROLE}_") $ROLE units done)"
exit 0
