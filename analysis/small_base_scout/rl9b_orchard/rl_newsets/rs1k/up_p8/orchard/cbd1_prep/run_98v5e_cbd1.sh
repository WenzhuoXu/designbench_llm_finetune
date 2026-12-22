#!/bin/bash
# run_98v5e_cbd1.sh: body of chain stage 98v5e_cbd1_9b = cbd1 training on the 98v4d pairs (coordinator 12-22: 98v5d aborted on
# its import check; the solver-side modules are now imported under python_pinned, pool / pairs / losses / trainer under
# the trainer Python envs/verl). Built from run_98v5d_cbd1.sh (amendments 1-12; SFT_GEMINI.md 3.4-3.6 with the
# coordinator gate, amendments 1-8). Built from mfr1_prep/run_98t_mfr1.sh.
#   code     $R9/impl_cbd1 (= impl_mfr1 + trainer.py dopt.mode cbd, losses.py dopt_cbd, pool.py four-family anchor units,
#            configs/b1_9b_cbd1.yaml, scripts/cbd_stage_9b.sh, scripts/phase_times_cbd.py; impl_cbd1/MD5SUMS)
#   data     $R9/cbd1_s5d/data (stage 98v4d, 1,201 pairs, 19 batches): pairs.jsonl, plan.json (64 pairs an update, one epoch), anchor_pool.jsonl
#            and QUOTAS.json (16 starts each of T1pub, T2pub, T3, T4 an update, one reply each); DATA.md5
#   run dir  $R9/cbd1e (fresh LoRA r64 / a128 on merged_fcr1g17; reference = adapter off; KL .05 low_var_kl on anchor
#            tokens; DPO beta .1 (pref1) on span-balanced pair weights + LUFFY y+ term; lr 1e-5 cosine; checkpoint every
#            update, resume at the next batch)
#   stop     the plan's last batch, or the trainer's think stop (anchor think-budget rate > .15 on two updates in a row:
#            cbd1/STOP_REQUEST), or touch cbd1/STOP_REQUEST by hand (stops after the update in progress).
# Phase times of update 1 against the hardware floor (cap1's rates on the same four H100): cbd1/phase_times_cbd1.txt and
# this log. Exit codes: 0 done / aborted (cbd1/ABORTED, no .failed marker); 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
P=$R9/rs1_prep
PK=$R9/pkb1_prep
X=${CBD1E_WALK_X:-$R9/cbd1_s5e}
DATA=$R9/cbd1_s5d/data
IMPL=$R9/impl_cbd1
HARN=$R9/harness_rs1
POOL=$R9/pool_pkb1
RUN=${CBD1E_WALK_RUN:-$R9/cbd1e}
KIT=$R9/t4d1_prep/kit
SITE=$R9/t4d1_prep/site
KIT3=$PK/kit_t3
T1C=$R9/lab27/t1c
ME=98v5e_cbd1_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $RUN/ABORTED; exit 0; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || abort "$UB missing"
. $UB
ub_guard $ME
[ -f $RUN/DONE ] && { log "$RUN/DONE exists: nothing to do"; exit 0; }
[ -e $DATA/DATA_DONE ] || abort "no $DATA/DATA_DONE (stage 98v4d did not finish: cbd1_s4d/ABORTED or STOP)"
(cd $DATA && md5sum -c --quiet DATA.md5) || abort "$DATA fails DATA.md5"
source $X/SPEC.env
: "${POOL_SHA1:?SPEC.env: POOL_SHA1 unset}" "${FAMILIES:?SPEC.env: FAMILIES unset}"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
[ -s $IMPL/scripts/cbd_stage_9b.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || abort "$IMPL lacks scripts/cbd_stage_9b.sh or fails its MD5SUMS"
Y=$IMPL/configs/b1_9b_cbd1.yaml
grep -q '^  mode: cbd ' $Y && grep -q '^  cbd_beta: 0.1 ' $Y && grep -q '^  cbd_think_line: 0.15 ' $Y \
  && grep -q '^    use_kl_loss: true' $Y && grep -q '^    kl_loss_coef: 0.05' $Y && grep -q '^  save_freq: 1' $Y \
  && grep -q '^      loss_mode: dopt_cbd ' $Y && grep -q '^    n: 1 ' $Y && grep -q '^        DOPT_LS_ASYNC: "0"' $Y \
  && grep -q '^      lr_scheduler_type: cosine ' $Y && grep -q '^    enable_sleep_mode: true' $Y && grep -q '^    enforce_eager: false' $Y \
  || abort "$Y lacks mode cbd / beta .1 / think line .15 / KL 0.05 / save_freq 1 / dopt_cbd / n 1 / LS_ASYNC 0 / cosine / sleep mode / enforce_eager false"
(cd $HARN && md5sum -c --quiet $P/HARNESS_RS1.md5) || abort "$HARN fails rs1_prep/HARNESS_RS1.md5"
(cd $KIT && md5sum -c --quiet KIT.md5) || abort "$KIT fails KIT.md5"
(cd $KIT3 && md5sum -c --quiet KIT_T3.md5) || abort "$KIT3 fails KIT_T3.md5"
(cd $T1C && md5sum -c --quiet $P/T1PUB_STACK.md5) || abort "the T1pub stack fails $P/T1PUB_STACK.md5"
[ -s $POOL/pool.jsonl ] && [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] || abort "$POOL/pool.jsonl sha1 is not $POOL_SHA1"
FPY=$W/dopt/solvers/bin/python_pinned
VPY=$W/envs/verl/bin/python
# solver side under the pinned solver Python (no torch): the harness worker as cbd_stage_9b.sh starts it
# (PYTHONPATH $HARN:$IMPL) and the fin worker t3val / t4val launch from it (kit + site on the path);
# trainer side under the trainer's Python: pool / pairs / losses / trainer (PYTHONPATH $HARN:$IMPL, as cbd_stage_9b.sh)
( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  PYTHONNOUSERSITE=1 PYTHONPATH=$HARN:$IMPL $FPY -c "import dopt_rl.harness_worker" \
  && PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$HARN:$IMPL $FPY -c "import dopt_rl.fin_worker" ) > /tmp/${ME}_imp_$$.log 2>&1 \
  || abort "harness worker / fin worker do not import under $FPY ($(tail -1 /tmp/${ME}_imp_$$.log | cut -c1-300))"
( PYTHONPATH=$HARN:$IMPL $VPY -c "import dopt_rl.pool, dopt_rl.pairs, dopt_rl.losses, dopt_rl.trainer" ) > /tmp/${ME}_impt_$$.log 2>&1 \
  || abort "pool / pairs / losses / trainer do not import under $VPY ($(grep -v Warning /tmp/${ME}_impt_$$.log | tail -1 | cut -c1-300))"
find $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache -name '*.lock' -delete 2>/dev/null
ST=$X/START.env
[ -s $ST ] || abort "$ST missing (merged_fcr1g17)"
STSHA=$(sha1sum < $ST | cut -c1-40)
if [ -s $RUN/START_USED.sha1 ]; then
  [ "$(cat $RUN/START_USED.sha1)" = "$STSHA" ] || abort "$ST changed since the run's first start"
fi
unset START_MODEL START_NAME
source $ST
: "${START_MODEL:?START.env: START_MODEL unset}"
[ -s $START_MODEL/MERGE.json ] || abort "start weights $START_MODEL/MERGE.json missing"
for p in "$IMPL" "$HARN" "$POOL" "$RUN" "$START_MODEL"; do
  case "$(realpath -m "$p")/" in $W/dopt_b1/*) abort "$p is inside the 27B run's $W/dopt_b1" ;; esac
done
Q=$RUN/QUOTAS.json
[ -s $Q ] || { cp $DATA/QUOTAS.json $Q.tmp && mv $Q.tmp $Q; } || abort "could not place $Q"
log "data: $(python3 -c "import json; p=json.load(open('$DATA/plan.json')); print(p['pairs'], 'pairs', len(p['batches']), 'batches; per family', p['counts'], '; shares of 64', p['shares'])" | cut -c1-600); anchors $(cat $Q)"
[ -n "${CBD1E_WALK_RUN:-}" ] && { log "walk: every check before the GPU wait passed (RUN $RUN)"; exit 0; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) still hold >= 5 GB after 10 min"
[ -s $RUN/START_USED.sha1 ] || { echo "$STSHA" > $RUN/START_USED.sha1.tmp && mv $RUN/START_USED.sha1.tmp $RUN/START_USED.sha1 && cp $ST $RUN/START_USED.env; }
SM_BAD=$RUN/checks/start_model_${SLURM_JOB_ID:-x}.failed; rm -f $SM_BAD
if [ -s $START_MODEL.SHA1SUMS ]; then
  ( cd $START_MODEL && sha1sum -c --quiet $START_MODEL.SHA1SUMS > $RUN/checks/start_model_${SLURM_JOB_ID:-x}.log 2>&1 || touch $SM_BAD ) &
fi
ck() { cat $RUN/ckpt_cbd/latest_checkpointed_iteration.txt 2>/dev/null || echo 0; }
C0=$(ck)
log "start: run $RUN, impl $IMPL, start '${START_NAME:-?}' $START_MODEL, resume from step $C0"
export DOPT_B1_9B_MODEL=$START_MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL DOPT_B1_9B_HARNESS=$HARN
export DOPT_B1_9B_FAMILIES="$FAMILIES" DOPT_B1_9B_CONFIG_NAME=b1_9b_cbd1 POOL_WAIT_MIN=0 POOL_DREL=orchard/project/dopt_b1_9b/pool_pkb1
export DOPT_B1_9B_T1PUB_STACK=$T1C/stack
export DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_CACHE=$RUN/fin_cache DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$SITE
export DOPT_PKB1_T3_KIT=$KIT3 DOPT_PKB1_T3_FIN_CACHE=$RUN/fin_cache_t3 DOPT_PKB1_QUOTAS=$Q
export DOPT_CBD_PAIRS=$DATA/pairs.jsonl DOPT_CBD_PLAN=$DATA/plan.json DOPT_CBD_ANCHOR_POOL=$DATA/anchor_pool.jsonl
setsid bash $IMPL/scripts/cbd_stage_9b.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping at step $(ck) (resumable from the last checkpoint)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $SM_BAD ]; then log "start model fails its SHA1SUMS"; stop_ep; abort "$START_MODEL fails $START_MODEL.SHA1SUMS"; fi
  if [ ! -s $RUN/phase_times_cbd1.txt ] && [ "$(ck)" -ge $((C0 + 1)) ]; then
    python3 $IMPL/scripts/phase_times_cbd.py $RUN $((C0 + 1)) > $RUN/phase_times_cbd1.tmp 2>&1 && mv $RUN/phase_times_cbd1.tmp $RUN/phase_times_cbd1.txt \
      && log "update $((C0 + 1)) (first of this start) phase times against the hardware floor: $(tr '\n' ';' < $RUN/phase_times_cbd1.txt | cut -c1-1200)"
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "cbd_stage_9b.sh ended rc=$rc at step $(ck)"
[ $rc -eq 0 ] || [ $rc -eq 75 ] || abort "cbd_stage_9b.sh rc=$rc ($(tail -3 $RUN/LOG.txt 2>/dev/null | tr '\n' ' ' | cut -c1-400))"
exit $rc
