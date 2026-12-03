#!/bin/bash
# Stage 10 of the Orchard dopt_sft chain (coordinator 12-03): the base Qwen3.8-27B arm on v4 heldout for
# all four families (drc stopped 12-03 03:45: its state marks T2, T4, T3 and T1 "claimed by orchard").
# Same episodes, seeds and settings as drc (dopt_v4_base_drc.sh), so the merged result is one measurement:
# B 40, thinking force-closed at 8,000, template-default effort (render kwargs {preserve_thinking: False}),
# 3 seeds, T 0.6 / top-p 0.95 / top-k 20, max-model-len 131072, the harness checkout's format v2 (FORMAT_V2).
# Two vLLM servers, TP 2 each (GPUs 0,1 and 2,3), CUDA graphs on, bound to 127.0.0.1; each family gets
# its own server. Inputs come from the trace relay on Drive (RELAYED marker), copied here by this script
# or by the login-node helper (dopt_v4_orchard_relay.sh). Exits when its families are done, or once the
# rows file exists and the running clients have finished, so the SFT stage can start.
set -uo pipefail
W=/project/community/wxu2
B=$W/dopt/solvers
H=$W/dopt/repo/harness
OUT=$W/dopt/runs/v4_heldout_base
IN=$W/dopt/data/families/v4
VPY=$W/envs/kshot/bin/python                    # vLLM 0.29.0 (as on drc)
MODEL=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
ROWS=$W/dopt_sft/rows/rows.jsonl
FAMS=${FAMS:-"T4 T3 T1 T2"}                    # all four (12-03 03:45: drc at its floor would end T2 near 09:15)
PER_SERVER=${PER_SERVER:-2}                     # families (30 episodes each) per TP2 server
MAX_SEQS=${MAX_SEQS:-30}                        # live sequences per server, sized to its KV: 1.34M tokens /
                                                # ~45k per sequence (prompt up to ~37k + 8k thinking); the rest queue
DREL=trace/scratch/dopt/data/families/v4
ORCH_REL=orchard/project/dopt/runs/v4_heldout_base
RC=${RCLONE:-rclone}
log() { echo "=== $(date '+%F %T') $*"; }
[ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: $H lacks dopt/FORMAT_V2"; exit 3; }
[ -f $B/env.sh ] || { log "ABORT: solver bundle $B missing"; exit 2; }
source $B/env.sh
export DOPT_CODE=$H PYTHONPATH=$H
HPY=$DOPT_PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT=$W/cache/vllm VLLM_NO_USAGE_STATS=1 XDG_CACHE_HOME=$W/cache/xdg
export TMPDIR=/tmp/dopt_base_${SLURM_JOB_ID:-$$}
mkdir -p $OUT/logs $OUT/state $OUT/partial $IN $TMPDIR $W/cache
cd $H
log "orchard base arm: families $FAMS max_model_len ${MAXLEN:-131072} on $(hostname); gpus $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"

port() { $HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
P0=$(port); P1=$(port)
SPS=()
for i in 0 1; do
  G=$([ $i -eq 0 ] && echo 0,1 || echo 2,3); P=$([ $i -eq 0 ] && echo $P0 || echo $P1)
  ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$G PATH=$(dirname $VPY):$PATH   # ninja etc. from the env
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
  $HPY - $OUT/partial "$FAMS" <<'EOF'
import json, os, sys, time
d, fams = sys.argv[1], sys.argv[2].split()
L = ["# base Qwen3.8-27B on v4 heldout, Orchard (partial: finished episodes only; updated %s)" % time.strftime("%Y-%m-%d %H:%M"), "",
     "| family | client done (3 = all seeds) | finished episodes | S_20 | S_B | feas@20 | feas@B | objective@20 / ordinary (median) | objective@B / ordinary (median) |",
     "|---|---|---|---|---|---|---|---|---|"]
fmt = lambda x: "-" if x is None else "%.3f" % x
for f in fams:
    p = os.path.join(d, "score_%s.json" % f)
    if not os.path.exists(p):
        continue
    sp = os.path.join(d, "..", "state", "%s.seeds" % f)
    seeds = open(sp).read().strip() if os.path.exists(sp) else "0"
    for m, v in json.load(open(p)).items():
        for fam, s in (v.get("families") or {}).items():
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (fam, seeds, s.get("n_episodes"), fmt(s.get("S_20")), fmt(s.get("S_B")),
                     fmt(s.get("feasible_rate_20")), fmt(s.get("feasible_rate_B")),
                     fmt(s.get("objective_20_over_ordinary_median")), fmt(s.get("objective_B_over_ordinary_median"))))
open(os.path.join(d, "summary.md"), "w").write("\n".join(L) + "\n")
EOF
}

ready() {     # inputs present (copied here or by the login helper) and the solver check passed
  local F=$1
  [ -f $OUT/state/$F.bad ] && return 1
  if [ ! -f $IN/$F/COPIED ]; then
    if [ -n "$($RC lsf gdrive:dopt_backup/$DREL/$F/RELAYED 2>/dev/null)" ]; then
      $RC copy gdrive:dopt_backup/$DREL/$F $IN/$F -l >> $OUT/logs/relay.log 2>&1 && touch $IN/$F/COPIED
    fi
    [ -f $IN/$F/COPIED ] || return 1
    log "$F: inputs present ($(wc -l < $IN/$F/heldout.jsonl) heldout)"
  fi
  if [ ! -f $OUT/state/$F.checked ]; then
    if $HPY -m dopt.solver_check $IN/$F/heldout.jsonl --per source --n 1 --out $OUT/state/$F.check.json > $OUT/logs/$F.check.log 2>&1; then
      touch $OUT/state/$F.checked; log "$F: solver check exact"
    else
      log "$F: SOLVER MISMATCH on orchard (logs/$F.check.log); family not run"; touch $OUT/state/$F.bad; return 1
    fi
  fi
  return 0
}

declare -A PID PORTOF FAILS LOAD
LOAD[$P0]=0; LOAD[$P1]=0
pick_port() {   # the server with the fewest running families, if below PER_SERVER
  local best="" b=99
  for P in $P0 $P1; do [ ${LOAD[$P]} -lt $b ] && { best=$P; b=${LOAD[$P]}; }; done
  [ $b -lt $PER_SERVER ] && echo $best
}
seeds() { cat $OUT/state/$1.seeds 2>/dev/null || echo 0; }
LASTP=0
while :; do
  for F in "${!PID[@]}"; do                       # reap finished clients
    kill -0 ${PID[$F]} 2>/dev/null && continue
    wait ${PID[$F]}; rc=$?
    log "$F: client exit $rc ($(tail -1 $OUT/logs/$F.client.log | cut -c1-200))"
    if [ $rc -eq 0 ]; then echo 3 > $OUT/state/$F.seeds
    else FAILS[$F]=$(( ${FAILS[$F]:-0} + 1 )); [ ${FAILS[$F]} -ge 3 ] && { touch $OUT/state/$F.bad; log "$F: 3 client failures; stopped"; }; fi
    LOAD[${PORTOF[$F]}]=$(( ${LOAD[${PORTOF[$F]}]} - 1 )); unset "PID[$F]"
    partial $F
    if [ $rc -eq 0 ]; then
      $HPY -m dopt.cli verify --episodes $OUT/episodes_$F --problems $IN/$F/heldout.jsonl --workers 16 --out $OUT/verify_$F.json > $OUT/logs/$F.verify.log 2>&1
      $HPY -m dopt.cli score --episodes $OUT/episodes_$F --out $OUT/score_$F.json >> $OUT/logs/$F.verify.log 2>&1
      touch $OUT/state/$F.done
      ~/bin/gbk.sh $OUT $ORCH_REL keep >> $OUT/logs/backup.log 2>&1 && log "$F: backed up to gdrive:dopt_backup/$ORCH_REL" \
        || log "$F: Drive backup from the compute node failed (the login helper retries)"
    fi
  done
  ROWS_NOW=0; [ -f $ROWS ] && ROWS_NOW=1
  if [ $ROWS_NOW -eq 0 ]; then
    for F in $FAMS; do
      [ $(seeds $F) -ge 3 ] && continue
      [ -n "${PID[$F]:-}" ] && continue
      P=$(pick_port); [ -n "$P" ] || break
      ready $F || continue
      PORTOF[$F]=$P; LOAD[$P]=$(( ${LOAD[$P]} + 1 ))
      log "$F: seeds 0-2 start on 127.0.0.1:$P"
      $HPY -m dopt.cli llm --problems $IN/$F/heldout.jsonl --base-url http://127.0.0.1:$P/v1 --model base \
        --tokenizer $MODEL --method base_qwen38 --actor-id Qwen/Qwen3.8-27B@1d4bf0f2 --seeds 3 \
        --concurrency ${CONC:-30} --think-budget 8000 --answer-cap 1024 --max-model-len ${MAXLEN:-131072} \
        --temperature 0.6 --top-p 0.95 --top-k 20 --no-token-ids --out $OUT/episodes_$F >> $OUT/logs/$F.client.log 2>&1 &
      PID[$F]=$!
    done
  fi
  if [ $(( $(date +%s) - LASTP )) -ge 1200 ]; then
    for F in $FAMS; do [ -d $OUT/episodes_$F ] && partial $F; done; LASTP=$(date +%s)
  fi
  left=0; for F in $FAMS; do [ -f $OUT/state/$F.bad ] && continue; [ $(seeds $F) -ge 3 ] || left=1; done
  if [ $left -eq 0 ] && [ ${#PID[@]} -eq 0 ]; then log "all families done"; break; fi
  if [ $ROWS_NOW -eq 1 ] && [ ${#PID[@]} -eq 0 ]; then log "rows file present and no client running: stage ends (SFT next)"; break; fi
  sleep 60
done
for F in $FAMS; do [ -d $OUT/episodes_$F ] && partial $F; done
log "done"
exit 0
