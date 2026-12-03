#!/bin/bash
# Base Qwen3.8-27B arm on v4 heldout (coordinator order 12-02 night), drc GPU 4 only.
# vLLM on 127.0.0.1 (GPU 4, under /storage/wxu/con1/arm/gpu4.lock); the harness client on drc CPUs
# with the relocatable solver bundle. Families start as their RELAYED marker appears on Drive
# (written by trace's dopt_v4_run.sh after its solver check): T2, T3 first, then T1, T4.
# Per family: copy v4/<FAM> from Drive, solver check (2 heldout records, exact), then
# 3 seeds x B 40, thinking force-closed at 8,000, template default effort (xhigh). Resumable.
# At the end (all four, or the deadline): stop vLLM, replay-verify, score, Drive backup (keep).
#   bash slurm/dopt_v4_base_drc.sh        (FAMS, HOURS, CONC overridable)
set -uo pipefail
R=/storage/wxu/dopt
H=$R/repo/harness
OUT=$R/runs/v4_heldout_base
IN=$R/data/families/v4
VPY=${VPY:-/storage/wenwenw/envs/vllm_drc/bin/python}       # vLLM 0.29.0
MODEL=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
GPU=4
UTIL=${UTIL:-0.85}                                           # <= 0.88 (legal_helper shares the GPU)
FAMS=${FAMS:-"T2 T3 T1 T4"}
HOURS=${HOURS:-12}
DREL=trace/scratch/dopt/data/families/v4
RC=${RCLONE:-rclone}
[ -f $R/solvers/env.sh ] || { echo "ABORT: solver bundle $R/solvers missing"; exit 2; }
source $R/solvers/env.sh
export DOPT_CODE=$H PYTHONPATH=$H
HPY=$DOPT_PY
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1
export HF_HOME=/storage/wxu/huggingface HF_HUB_CACHE=/storage/wxu/huggingface/hub
export XDG_CACHE_HOME=$R/cache/xdg PIP_CACHE_DIR=$R/cache/pip CONDA_PKGS_DIRS=$R/cache/conda_pkgs
export VLLM_CACHE_ROOT=$R/cache/vllm CUDA_CACHE_PATH=$R/cache/nv VLLM_NO_USAGE_STATS=1 TMPDIR=$R/tmp
mkdir -p $OUT/logs $OUT/state $IN $R/tmp $R/cache
cd $H
END=$(( $(date +%s) + HOURS * 3600 ))
log() { echo "=== $(date '+%F %T') $*"; }
log "v4 base arm: families $FAMS, GPU $GPU"
exec 9>/storage/wxu/con1/arm/gpu4.lock
flock 9; log "holding gpu4.lock"
USED=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
while [ "${USED:-99999}" -ge 5000 ]; do sleep 120; USED=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); done
PORT=$($HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $VPY -m vllm.entrypoints.openai.api_server --model $MODEL --served-model-name base \
  --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization $UTIL \
  --max-num-seqs ${MAX_SEQS:-64} --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' ) > $OUT/logs/vllm.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited"; tail -30 $OUT/logs/vllm.log; exit 7; }
  [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT: vLLM not ready in 1 h"; exit 7; }
  sleep 10
done
log "server ready on 127.0.0.1:$PORT"

# Seeds are run breadth first: seed 0 of every family that has landed before seed 1 of any, so that
# one full seed over all four families exists as early as possible. A family's progress is the
# number of seeds finished (state/<FAM>.seeds).
ready() {   # copy + solver check once; 0 when the family can run
  local F=$1
  [ -f $OUT/state/$F.bad ] && return 1
  if [ ! -f $OUT/state/$F.copied ]; then
    [ -n "$($RC lsf gdrive:dopt_backup/$DREL/$F/RELAYED 2>/dev/null)" ] || return 1
    $RC copy gdrive:dopt_backup/$DREL/$F $IN/$F -l >> $OUT/logs/relay.log 2>&1 || return 1
    touch $OUT/state/$F.copied; log "$F: copied from Drive ($(wc -l < $IN/$F/heldout.jsonl) heldout)"
  fi
  if [ ! -f $OUT/state/$F.checked ]; then
    if $HPY -m dopt.solver_check $IN/$F/heldout.jsonl --n 2 --out $OUT/state/$F.check.json > $OUT/logs/$F.check.log 2>&1; then
      touch $OUT/state/$F.checked; log "$F: solver check exact"
    else
      log "$F: SOLVER MISMATCH on drc (see logs/$F.check.log); family not run"; touch $OUT/state/$F.bad; return 1
    fi
  fi
  return 0
}
declare -A PID KS FAILS
seeds() { cat $OUT/state/$1.seeds 2>/dev/null || echo 0; }
mkdir -p $OUT/partial
partial() {   # per-family partial score after each completed seed: $OUT/partial/score_<FAM>.json + summary.md
  local F=$1
  $HPY -m dopt.cli score --episodes $OUT/episodes_$F --out $OUT/partial/score_$F.json > /dev/null 2>&1
  $HPY - $OUT/partial "$FAMS" <<'EOF'
import json, os, sys, time
d, fams = sys.argv[1], sys.argv[2].split()
L = ["# base Qwen3.8-27B on v4 heldout (partial: finished episodes only; updated %s)" % time.strftime("%Y-%m-%d %H:%M"), "",
     "| family | client done (3 = all seeds) | finished episodes | S_20 | S_B | feas@20 | feas@B | objective@20 / ordinary (median) | objective@B / ordinary (median) |",
     "|---|---|---|---|---|---|---|---|---|"]
for f in fams:
    p = os.path.join(d, "score_%s.json" % f)
    if not os.path.exists(p):
        continue
    for m, v in json.load(open(p)).items():
        for fam, s in (v.get("families") or {}).items():
            seeds = open(os.path.join(d, "..", "state", "%s.seeds" % f)).read().strip() if os.path.exists(os.path.join(d, "..", "state", "%s.seeds" % f)) else "0"
            fmt = lambda x: "-" if x is None else "%.3f" % x
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (fam, seeds, s.get("n_episodes"), fmt(s.get("S_20")), fmt(s.get("S_B")),
                     fmt(s.get("feasible_rate_20")), fmt(s.get("feasible_rate_B")),
                     fmt(s.get("objective_20_over_ordinary_median")), fmt(s.get("objective_B_over_ordinary_median"))))
open(os.path.join(d, "summary.md"), "w").write("\n".join(L) + "\n")
EOF
}
while :; do
  for F in "${!PID[@]}"; do                       # reap finished clients
    kill -0 ${PID[$F]} 2>/dev/null && continue
    wait ${PID[$F]}; rc=$?
    log "$F: seed $(( ${KS[$F]} - 1 )) client exit $rc ($(tail -1 $OUT/logs/$F.client.log | cut -c1-200))"
    if [ $rc -eq 0 ]; then echo ${KS[$F]} > $OUT/state/$F.seeds; partial $F; log "$F: score -> $OUT/partial/summary.md"
    else FAILS[$F]=$(( ${FAILS[$F]:-0} + 1 )); [ ${FAILS[$F]} -ge 3 ] && { touch $OUT/state/$F.bad; log "$F: 3 client failures; stopped"; }; fi
    unset "PID[$F]"
  done
  # every landed family runs all 3 seeds at once (one client each): decode is memory-bound, so the
  # batch, not the seed order, sets throughput (10 requests gave 254 tok/s at 21% KV use)
  for F in $FAMS; do
    k=$(seeds $F); [ $k -ge 3 ] && continue
    [ -n "${PID[$F]:-}" ] && continue
    ready $F || continue
    KS[$F]=3; log "$F: seeds 0-2 start"
    $HPY -m dopt.cli llm --problems $IN/$F/heldout.jsonl --base-url http://127.0.0.1:$PORT/v1 --model base \
      --tokenizer $MODEL --method base_qwen38 --actor-id Qwen/Qwen3.8-27B@1d4bf0f2 --seeds 3 \
      --concurrency ${CONC:-30} --think-budget 8000 --answer-cap 1024 --max-model-len 65536 \
      --temperature 0.6 --top-p 0.95 --top-k 20 --no-token-ids --out $OUT/episodes_$F >> $OUT/logs/$F.client.log 2>&1 &
    PID[$F]=$!
  done
  if [ $(( $(date +%s) - ${LASTP:-0} )) -ge 1200 ]; then  # partial scores from finished episodes every 20 min
    for F in $FAMS; do [ -d $OUT/episodes_$F ] && partial $F; done; LASTP=$(date +%s)
  fi
  left=0; for F in $FAMS; do [ -f $OUT/state/$F.bad ] && continue; [ $(seeds $F) -ge 3 ] || left=1; done
  [ $left -eq 0 ] && [ ${#PID[@]} -eq 0 ] && break
  [ $(date +%s) -ge $END ] && { log "deadline; waiting for running clients"; wait; break; }
  sleep 120
done
kill -TERM -- -$SP 2>/dev/null; sleep 15
for F in $FAMS; do
  [ -d $OUT/episodes_$F ] || continue
  $HPY -m dopt.cli verify --episodes $OUT/episodes_$F --problems $IN/$F/heldout.jsonl --workers 16 --out $OUT/verify_$F.json
  $HPY -m dopt.cli score --episodes $OUT/episodes_$F --out $OUT/score_$F.json
done
~/bin/gbk.sh $OUT drc/storage/dopt/runs/v4_heldout_base keep
log "done"
