#!/bin/bash
# Criterion 2, reference lines base Qwen3.5-9B and base Qwen3.8-27B (coordinator 12-18 23:00, item A): held-out episodes
# on the line's four current files under the contract of the line's own evaluation, on drc.
# Contract read from Orchard dopt_b1_9b/txr1_prep/eval_txr1.sh -> rs1_prep/measure_orch_rs1.sh (md5 6c72dd0e) and its drc
# counterpart lab27s8/measure_drc_lab27s8o.sh:
#   harness dopt of commit 55159df (drc pkb1/harness_rs1, per-file md5 equal to Orchard dopt_b1_9b/harness_rs1),
#   solver bundle /storage/wxu/dopt/solvers env.sh + env_pinned.sh, T1pub stack t1pub/stack/agfeas (equal to Orchard
#   lab27/t1c/stack/agfeas up to its own absolute paths), SEED_PHASES "3" (seeds 0-2 in one phase),
#   dopt.cli llm --think-budget 8000 --answer-cap 1024 --max-model-len 131072, sampling T 1.0, top-p .95, top-k 20,
#   presence penalty 1.5, --no-token-ids, then dopt.cli verify and dopt.cli score per family.
# Differences from the line's client, none in what an episode sees: no merged adapter (the arm is a bare base model, so no
# MERGE.json check and the actor id names the snapshot); TOKENIZER is the served model's own snapshot; no table step
# (as in the line's client); no Drive step (outputs stay under /storage/wxu/done_c2).
# Env from the caller: M (output dir), URLS, ARM_METHOD, ARM_ACTOR, ARM_CKPT, TOKENIZER, FAMS, CONC, PF_<F>.
set -uo pipefail
M=${M:?M unset}; URLS=${URLS:?URLS unset}; TOKENIZER=${TOKENIZER:?TOKENIZER unset}
: "${ARM_METHOD:?}" "${ARM_ACTOR:?}" "${ARM_CKPT:?}"
SOLV=/storage/wxu/dopt/solvers
H=/home/wxu/dopt_9b/pkb1/harness_rs1
FAMS=${FAMS:-"T1pub T4 T3 T2pub"}
CONC=${CONC:-16}
NS=${NS:-3}
SAMPLING="--temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5"
SERVED=${SERVED:-rl9b}
pf() { local v="PF_$1"; echo "${!v:?PF_$1 unset}"; }
log() { echo "=== $(date '+%F %T') $*" | tee -a $M/LOG.txt; }
mkdir -p $M/logs $M/state $M/runs $M/tmp
export TMPDIR=$M/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
[ -f $H/dopt/FORMAT_V2 ] && [ "$(cat $H/COMMIT)" = 55159df ] || { log "ABORT: harness $H is not 55159df"; exit 3; }
export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh; export DOPT_CODE=$H PYTHONPATH=$H
export DOPT_AGFEAS=/home/wxu/dopt_9b/t1pub/stack/agfeas AGF_TMP=$TMPDIR/agf OMP_NUM_THREADS=1; mkdir -p $AGF_TMP
HPY=$DOPT_PY
for U in ${URLS//,/ }; do
  curl -s --max-time 60 "${U%/}/models" | grep -q "\"$SERVED\"" || { log "ABORT: $U does not serve '$SERVED'"; exit 6; }
done
log "$ARM_METHOD ($ARM_ACTOR): endpoint $URLS; families $FAMS; CONC $CONC; seeds 0-$((NS - 1)); harness $(cat $H/COMMIT)"
for F in $FAMS; do log "$F problems: $(pf $F) ($(wc -l < $(pf $F)) problems, md5 $(md5sum < $(pf $F) | cut -c1-8))"; done

ready() {
  local F=$1
  [ -f $M/state/$F.bad ] && return 1
  [ -f $M/state/$F.checked ] && return 0
  if $HPY -m dopt.solver_check $(pf $F) --per source --n 1 --out $M/state/$F.check.json > $M/logs/$F.check.log 2>&1; then
    touch $M/state/$F.checked; log "$F: solver check exact"
  else
    log "$F: SOLVER MISMATCH (logs/$F.check.log); family not run"; touch $M/state/$F.bad; return 1
  fi
}

declare -A PID=() FAILS=()
while :; do
  for K in "${!PID[@]}"; do
    kill -0 ${PID[$K]} 2>/dev/null && continue
    wait ${PID[$K]}; rc=$?; F=$K
    log "$F: client exit $rc ($(tail -1 $M/logs/$F.client.log | cut -c1-200))"
    unset "PID[$K]"
    if [ $rc -eq 0 ]; then
      touch $M/state/$F.done
      $HPY -m dopt.cli verify --episodes $M/runs/episodes_$F --problems $(pf $F) --workers 8 \
        --out $M/runs/verify_$F.json > $M/logs/$F.verify.log 2>&1
      $HPY -m dopt.cli score --episodes $M/runs/episodes_$F --out $M/runs/score_$F.json >> $M/logs/$F.verify.log 2>&1
      log "$F verify: $(head -c 160 $M/runs/verify_$F.json | tr -d '\n')"
    else
      FAILS[$K]=$(( ${FAILS[$K]:-0} + 1 ))
      [ ${FAILS[$K]} -ge 3 ] && { touch $M/state/$F.bad; log "$F: 3 client failures; stopped"; }
    fi
  done
  for F in $FAMS; do
    [ -f $M/state/$F.done ] || [ -f $M/state/$F.bad ] || [ -n "${PID[$F]:-}" ] && continue
    ready $F || continue
    log "$F: seeds 0-$((NS - 1)) start"
    $HPY -m dopt.cli llm --problems $(pf $F) --base-url $URLS --model $SERVED \
      --tokenizer $TOKENIZER --method $ARM_METHOD --actor-id "$ARM_ACTOR" --checkpoint "$ARM_CKPT" \
      --seeds $NS --concurrency $CONC --think-budget 8000 --answer-cap 1024 --max-model-len 131072 $SAMPLING \
      --no-token-ids --out $M/runs/episodes_$F >> $M/logs/$F.client.log 2>&1 &
    PID[$F]=$!
  done
  left=0
  for F in $FAMS; do [ -f $M/state/$F.done ] || [ -f $M/state/$F.bad ] || left=1; done
  if [ $left -eq 0 ] && [ ${#PID[@]} -eq 0 ]; then log "all families ended"; break; fi
  sleep 60
done
for F in $FAMS; do [ -f $M/state/$F.bad ] && exit 7; done
log "done"
