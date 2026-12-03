#!/bin/bash
# Stage 15 of the Orchard dopt_sft chain (coordinator orders 12-03 09:50 and 10:10): the base Qwen3.8-27B on
# v4 TRAIN problems, the on-policy source of the B1 prefix pool (B1 starts from the base model; the cold start
# is dropped). Runs right after stage 10 exits. Settings as stage 10: two vLLM servers TP 2 (GPUs 0,1 and
# 2,3), max-model-len 131072, max-num-seqs 30 per server, format v2 (FORMAT_V2), B 40, thinking force-closed
# at 8,000, template-default effort, T 0.6 / top-p 0.95 / top-k 20; seed 0 only.
# Problems (10:10): 12 train problems per family for T1, T3 and T4 (36), 6 repair + 6 headroom starts each,
# every group once before any repeats within a start kind (dopt.pilot pick-train). All T2 stays with drc,
# whose claims ($OUT/state/drc_claims.txt, copied from Drive by the login helper) are excluded as well.
# The stage exits when those episodes are done. Per-decision checkpoints: a restart resumes every
# unfinished episode. Output: $OUT/episodes_<F>/base_qwen38/<pid>__s0.jsonl; finished episodes reach Drive
# under orchard/project/dopt/runs/v4_train_base (this stage every 20 min when the node has a Drive route,
# the login helper every 10 min) and trace (dopt_v4_train_sync_trace.sh). Partial summary: finished only.
set -uo pipefail
W=/project/community/wxu2
B=$W/dopt/solvers
H=$W/dopt/repo/harness
OUT=$W/dopt/runs/v4_train_base
IN=$W/dopt/data/families/v4
VPY=$W/envs/kshot/bin/python                    # vLLM 0.29.0 (as stage 10 and drc)
MODEL=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
FAMS=${FAMS:-"T4 T1 T3"}                     # all T2 stays with drc (10:10)
NREP=${NREP:-6}; NHEAD=${NHEAD:-6}              # per family (10:10)
PER_SERVER=${PER_SERVER:-2}                     # families per TP2 server (T4+T1 on one, T3 on the other)
MAX_SEQS=${MAX_SEQS:-30}                        # live sequences per server (as stage 10); the rest queue
REL=orchard/project/dopt/runs/v4_train_base
RC=${RCLONE:-rclone}
log() { echo "=== $(date '+%F %T') $*"; }
[ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: $H lacks dopt/FORMAT_V2"; exit 3; }
[ -f $B/env.sh ] || { log "ABORT: solver bundle $B missing"; exit 2; }
source $B/env.sh
export DOPT_CODE=$H PYTHONPATH=$H
HPY=$DOPT_PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT=$W/cache/vllm VLLM_NO_USAGE_STATS=1 XDG_CACHE_HOME=$W/cache/xdg
export TMPDIR=/tmp/dopt_trainbase_${SLURM_JOB_ID:-$$}
mkdir -p $OUT/logs $OUT/state $OUT/partial $TMPDIR $W/cache
cd $H

# problems per family: NREP repair + NHEAD headroom train starts, groups first, minus drc's claims
RUN=""
for F in $FAMS; do
  [ -s $IN/$F/train.jsonl ] || { log "$F: $IN/$F/train.jsonl missing; family left out"; continue; }
  if [ "$F" = T2 ] && [ ! -s $OUT/state/drc_claims.txt ]; then
    log "T2: no drc claims file ($OUT/state/drc_claims.txt); T2 left to drc"; continue
  fi
  if [ ! -s $OUT/problems_$F.jsonl ]; then        # chosen once; a restart keeps the same set
    $HPY -m dopt.pilot pick-train --problems $IN/$F/train.jsonl --out $OUT/problems_$F.jsonl         --n-repair $NREP --n-headroom $NHEAD --exclude $OUT/state/drc_claims.txt > $OUT/logs/$F.pick.log 2>&1       || { log "$F: pick failed ($(tail -1 $OUT/logs/$F.pick.log))"; rm -f $OUT/problems_$F.jsonl; continue; }
    log "$F: picked $(tail -1 $OUT/logs/$F.pick.log)"
  fi
  n=$(wc -l < $OUT/problems_$F.jsonl)
  if [ "$n" -eq 0 ]; then log "$F: every train problem claimed by drc"; continue; fi
  if [ ! -f $OUT/state/$F.checked ]; then
    if $HPY -m dopt.solver_check $IN/$F/train.jsonl --per source --n 1 --out $OUT/state/$F.check.json > $OUT/logs/$F.check.log 2>&1; then
      touch $OUT/state/$F.checked
    else
      log "$F: SOLVER MISMATCH on orchard (logs/$F.check.log); family left out"; continue
    fi
  fi
  RUN="$RUN $F"; log "$F: $n train problems (solver check exact)"
done
RUN=${RUN# }
[ -n "$RUN" ] || { log "no family to run"; exit 0; }
log "orchard base on v4 train: families $RUN max_model_len ${MAXLEN:-131072} on $(hostname); gpus $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"

port() { $HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
P0=$(port); P1=$(port)
SPS=()
for i in 0 1; do
  G=$([ $i -eq 0 ] && echo 0,1 || echo 2,3); P=$([ $i -eq 0 ] && echo $P0 || echo $P1)
  ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$G PATH=$(dirname $VPY):$PATH
    exec setsid $VPY -m vllm.entrypoints.openai.api_server \
      --model $MODEL --served-model-name base --host 127.0.0.1 --port $P --dtype bfloat16 --tensor-parallel-size 2 \
      --max-model-len ${MAXLEN:-131072} --gpu-memory-utilization 0.90 --max-num-seqs $MAX_SEQS --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"video":0}' ) > $OUT/logs/vllm_$i.log 2>&1 &
  SPS+=($!)
done
cleanup() { for s in "${SPS[@]}"; do kill -TERM -- -$s 2>/dev/null; done; sleep 10; for s in "${SPS[@]}"; do kill -KILL -- -$s 2>/dev/null; done; }
trap cleanup EXIT
T0=$(date +%s)
for P in $P0 $P1; do
  until curl -sf "http://127.0.0.1:$P/v1/models" >/dev/null 2>&1; do
    for s in "${SPS[@]}"; do kill -0 $s 2>/dev/null || { log "ABORT: a vLLM server exited"; tail -30 $OUT/logs/vllm_*.log; exit 7; }; done
    [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT: vLLM not ready in 1 h"; exit 7; }
    sleep 10
  done
done
log "servers ready on 127.0.0.1:$P0 (gpus 0,1) and 127.0.0.1:$P1 (gpus 2,3)"

partial() {   # per-family partial score from finished episodes: $OUT/partial/score_<FAM>.json + summary.md
  local F=$1
  $HPY -m dopt.cli score --episodes $OUT/episodes_$F --out $OUT/partial/score_$F.json > /dev/null 2>&1
  $HPY - $OUT/partial "$RUN" <<'EOF'
import json, os, sys, time
d, fams = sys.argv[1], sys.argv[2].split()
L = ["# base Qwen3.8-27B on v4 train, Orchard (partial: finished episodes only; updated %s)" % time.strftime("%Y-%m-%d %H:%M"), "",
     "| family | finished episodes | S_20 | S_B | feas@20 | feas@B | objective@20 / ordinary (median) | objective@B / ordinary (median) |",
     "|---|---|---|---|---|---|---|---|"]
fmt = lambda x: "-" if x is None else "%.3f" % x
for f in fams:
    p = os.path.join(d, "score_%s.json" % f)
    if not os.path.exists(p):
        continue
    for m, v in json.load(open(p)).items():
        for fam, s in (v.get("families") or {}).items():
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (fam, s.get("n_episodes"), fmt(s.get("S_20")), fmt(s.get("S_B")),
                     fmt(s.get("feasible_rate_20")), fmt(s.get("feasible_rate_B")),
                     fmt(s.get("objective_20_over_ordinary_median")), fmt(s.get("objective_B_over_ordinary_median"))))
open(os.path.join(d, "summary.md"), "w").write("\n".join(L) + "\n")
EOF
}
relay() {     # finished episodes to Drive (no .partial); the login helper does the same when this fails
  $RC copy $OUT gdrive:dopt_backup/$REL --exclude '*.partial' --exclude 'logs/vllm_*' -l --contimeout 20s --timeout 120s \
    >> $OUT/logs/relay_node.log 2>&1
}

declare -A PID PORTOF FAILS LOAD
LOAD[$P0]=0; LOAD[$P1]=0
pick_port() {   # the server with the fewest running families, if below PER_SERVER
  local best="" b=99
  for P in $P0 $P1; do [ ${LOAD[$P]} -lt $b ] && { best=$P; b=${LOAD[$P]}; }; done
  [ $b -lt $PER_SERVER ] && echo $best
}
LASTP=0
while :; do
  for F in "${!PID[@]}"; do                       # reap finished clients
    kill -0 ${PID[$F]} 2>/dev/null && continue
    wait ${PID[$F]}; rc=$?
    log "$F: client exit $rc ($(tail -1 $OUT/logs/$F.client.log | cut -c1-200))"
    if [ $rc -eq 0 ]; then touch $OUT/state/$F.ran
    else FAILS[$F]=$(( ${FAILS[$F]:-0} + 1 )); [ ${FAILS[$F]} -ge 3 ] && { touch $OUT/state/$F.bad; log "$F: 3 client failures; stopped"; }; fi
    LOAD[${PORTOF[$F]}]=$(( ${LOAD[${PORTOF[$F]}]} - 1 )); unset "PID[$F]"
    partial $F
    if [ $rc -eq 0 ]; then
      $HPY -m dopt.cli verify --episodes $OUT/episodes_$F --problems $OUT/problems_$F.jsonl --workers 16 --out $OUT/verify_$F.json > $OUT/logs/$F.verify.log 2>&1
      $HPY -m dopt.cli score --episodes $OUT/episodes_$F --out $OUT/score_$F.json >> $OUT/logs/$F.verify.log 2>&1
      touch $OUT/state/$F.done
      log "$F: verify $(head -c 160 $OUT/verify_$F.json | tr -d '\n')"
      relay && log "$F: relayed to gdrive:dopt_backup/$REL" || log "$F: Drive relay from the node failed (the login helper relays)"
    fi
  done
  for F in $RUN; do
    [ -f $OUT/state/$F.done ] && continue
    [ -f $OUT/state/$F.bad ] && continue
    [ -n "${PID[$F]:-}" ] && continue
    P=$(pick_port); [ -n "$P" ] || break
    PORTOF[$F]=$P; LOAD[$P]=$(( ${LOAD[$P]} + 1 ))
    log "$F: seed 0 start on 127.0.0.1:$P ($(wc -l < $OUT/problems_$F.jsonl) problems)"
    $HPY -m dopt.cli llm --problems $OUT/problems_$F.jsonl --base-url http://127.0.0.1:$P/v1 --model base \
      --tokenizer $MODEL --method base_qwen38 --actor-id Qwen/Qwen3.8-27B@1d4bf0f2 --seeds 1 \
      --concurrency ${CONC:-$(wc -l < $OUT/problems_$F.jsonl)} --think-budget 8000 --answer-cap 1024 --max-model-len ${MAXLEN:-131072} \
      --temperature 0.6 --top-p 0.95 --top-k 20 --no-token-ids --out $OUT/episodes_$F >> $OUT/logs/$F.client.log 2>&1 &
    PID[$F]=$!
  done
  if [ $(( $(date +%s) - LASTP )) -ge 1200 ]; then
    for F in $RUN; do [ -d $OUT/episodes_$F ] && partial $F; done; relay; LASTP=$(date +%s)
  fi
  left=0; for F in $RUN; do [ -f $OUT/state/$F.bad ] && continue; [ -f $OUT/state/$F.done ] || left=1; done
  if [ $left -eq 0 ] && [ ${#PID[@]} -eq 0 ]; then log "all families done"; break; fi
  sleep 60
done
for F in $RUN; do [ -d $OUT/episodes_$F ] && partial $F; done
relay
date -Is > $OUT/state/ALL_DONE
log "done"
exit 0
