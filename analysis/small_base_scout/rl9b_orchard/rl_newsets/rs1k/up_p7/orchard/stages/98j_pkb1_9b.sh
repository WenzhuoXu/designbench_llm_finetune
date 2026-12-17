#!/bin/bash
# 98j_pkb1_9b: path stage 6 = pkb1, pass@K basin-jump RL across T4, T3, T1pub (coordinator 12-17 00:30;
# analysis/training_path_20261215/STAGE6_GEMINI.md with the amendments of PATH.md block "Stage 6 (pkb1), settled 12-17
# 00:30"; page PAGE_rs1k.md section 20).
#   code     $R9/impl_pkb1 (= impl_imp1d + finished-basin values through each family's training-only operator:
#            T4 fin_t4d1 class registry, T3 fin_t3f radii-only, T1pub L_20 with M fixed (lsv1's cache key); return G+ of
#            the sibling's own lineage weighted by w(c) = .3 + .7 (41 - c) / 40, D <= 0 on a worse-finishing replacing
#            incumbent; max@K_c leave-one-out advantage on G+, RLOO on D (adv_version pkb1, configs/b1_9b_pkb1.yaml
#            dopt.pkpo_K); draw per (cell, class) from QUOTAS.json; impl_pkb1/MD5SUMS)
#   draw     64 starts x 8 siblings an update; window 3 counted calls on improve cells, 2 on repair; j = 0 rows trained;
#            variant A (T4|improve 24, T1pub|improve 12) or B (T1pub|improve 24, T4|improve 12), T3|improve 8, repair
#            T1pub 8 / T3 7 / T4 5, shifts of 4 from the lead cell (pkb1/VARIANT.yaml); counts in pkb1/QUOTAS.json written
#            at the first start by scripts/quotas_pkb1.py from the pool's report
#   kits     T4: t4d1_prep/kit (KIT.md5) + t4d1_prep/site; T3: pkb1_prep/kit_t3 (KIT_T3.md5; fin_bundle/harness ->
#            harness_rs1); T1pub: lab27/t1c/stack (rs1_prep/T1PUB_STACK.md5) and DOPT_LS_SEED = stage 5's searches
#   pool     $R9/pool_pkb1 (sha1 in pkb1_prep/SPEC.env): pool_t4d1 (T4), pool_imp1c (T1pub, T3 repair) and the drc
#            collection of merged_rs1k3g26 (shard sha1 equal to Orchard's) on the 88 T4 boards, 50 T3 frames, 9 circuits
#   run dir  $R9/pkb1 (fresh LoRA r64 / a128, KL .05 low_var_kl to START_MODEL, lr 1e-5, token-mean)
#   start    pkb1_prep/decide_start_pkb1.sh (rule in start_rule_pkb1.py) writes $RUN/START.env, VARIANT.yaml and
#            START_RULE.json at the first start: imp1's stop checkpoint merged on merged_rs1k3g26, or merged_rs1k3g26.
# Stop: the progress rule (mode gpg_mix1_pkb1, window 6), the think line (progress.jsonl think_budget above .15 on two
# updates in a row: this script touches STOP_REQUEST), or touch dopt_b1_9b/pkb1/STOP_REQUEST. Held-out: 98k_evalpkb1_9b.
# Exit codes as 98c; 3 also: stage 98i neither ended nor failed, or the start rule / quotas failed; 4 also:
# MD5SUMS_stage_pkb1, KIT_T3.md5; 6 a finisher does not import.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
P=$R9/rs1_prep
PK=$R9/pkb1_prep
IMPL=$R9/impl_pkb1
HARN=$R9/harness_rs1
POOL=$R9/pool_pkb1
RUN=$R9/pkb1
KIT=$R9/t4d1_prep/kit
SITE=$R9/t4d1_prep/site
KIT3=$PK/kit_t3
T1C=$R9/lab27/t1c
ME=98j_pkb1_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
[ -f $RUN/DONE ] && { log "$RUN/DONE exists: nothing to do"; exit 0; }
# pool_pkb1 is placed (copy checked file by file) before SPEC.env is written (pkb1_prep/node_steps_pkb1.sh place): wait for
# SPEC.env, resumable on a chain USR1 (coordinator 12-17 08:30: never start on a missing or partial pool)
if [ ! -s $PK/SPEC.env ]; then
  WSTART=/tmp/${ME}_wait_${SLURM_JOB_ID:-$$}; touch $WSTART
  log "waiting for $PK/SPEC.env (pool_pkb1 not placed yet)"
  until [ -s $PK/SPEC.env ]; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $WSTART ]; then
      log "chain USR1 while waiting for the pool: stopped (resumable)"; ub_fix_marker $ME; rm -f $WSTART; ub_fix_marker $ME; exit 75
    fi
    sleep 30
  done
  rm -f $WSTART; log "$PK/SPEC.env present: pool_pkb1 placed"
fi
source $PK/SPEC.env
: "${POOL_SHA1:?SPEC.env: POOL_SHA1 unset}" "${FAMILIES:?SPEC.env: FAMILIES unset}"
(cd $PK && md5sum -c --quiet MD5SUMS_stage_pkb1) || { log "ABORT: $PK fails MD5SUMS_stage_pkb1"; exit 4; }
[ -e $CHAIN_DIR/stages/98i_evalimp1_9b.done ] || [ -e $CHAIN_DIR/stages/98i_evalimp1_9b.failed ] || [ -e $R9/imp1_eval/STOP ] \
  || [ -e $CHAIN_DIR/stages/98h_imp1d_9b.failed ] \
  || { log "ABORT: stage 98i has neither ended nor failed (and 98h_imp1d did not fail)"; exit 3; }
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
[ -s $IMPL/scripts/b1_stage_9b.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or fails its MD5SUMS"; exit 4; }
Y=$IMPL/configs/b1_9b_pkb1.yaml
grep -q '^    use_kl_loss: true' $Y && grep -q '^    kl_loss_coef: 0.05' $Y && grep -q '^  save_freq: 1' $Y \
  && grep -q '^    enable_sleep_mode: true' $Y && grep -q '^    enforce_eager: false' $Y && grep -q '^  adv_version: pkb1' $Y \
  || { log "ABORT: $Y lacks KL 0.05 / save_freq 1 / sleep mode / enforce_eager false / adv_version pkb1"; exit 4; }
(cd $HARN && md5sum -c --quiet $P/HARNESS_RS1.md5) || { log "ABORT: $HARN fails rs1_prep/HARNESS_RS1.md5"; exit 4; }
(cd $KIT && md5sum -c --quiet KIT.md5) || { log "ABORT: $KIT fails KIT.md5"; exit 4; }
(cd $KIT3 && md5sum -c --quiet KIT_T3.md5) && [ "$(readlink -f $KIT3/fin_bundle/harness)" = "$(readlink -f $HARN)" ] \
  || { log "ABORT: $KIT3 fails KIT_T3.md5 or fin_bundle/harness is not $HARN"; exit 4; }
(cd $T1C && md5sum -c --quiet $P/T1PUB_STACK.md5) || { log "ABORT: the T1pub stack fails $P/T1PUB_STACK.md5"; exit 4; }
[ -s $POOL/pool.jsonl ] && [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] \
  || { log "ABORT: $POOL/pool.jsonl missing or its sha1 is not $POOL_SHA1"; exit 4; }
FPY=$W/dopt/solvers/bin/python_pinned
( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$HARN:$IMPL $FPY -c "import quadprog, fin_t4d1, dopt_rl.fin_worker, dopt_rl.t4val, dopt_rl.t3val, dopt_rl.pkval" \
  && cd $KIT3 && PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT3 $FPY -c "import fin_t3f, dopt.families" ) > /tmp/${ME}_fin_$$.log 2>&1 \
  || { log "ABORT: a finisher does not import under $FPY ($(tail -1 /tmp/${ME}_fin_$$.log | cut -c1-300))"; exit 6; }
mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache $RUN/fin_cache_t3
find $RUN/fin_cache $RUN/fin_cache_t3 -name '*.lock' -delete 2>/dev/null   # locks a stopped job left (no finisher runs yet)
# first start: the start rule (CPU, this node) writes $RUN/START.env, VARIANT.yaml, START_RULE.json
ST=$RUN/START.env
if [ ! -s $ST ]; then
  log "start rule: decide_start_pkb1.sh (imp1's stop line, stage 98i's tables and episodes; a checkpoint start is merged into $R9/merged_imp1g<N>)"
  setsid bash $PK/decide_start_pkb1.sh $RUN > $RUN/logs/decide_start_${SLURM_JOB_ID:-x}.log 2>&1 &
  DP=$!
  while kill -0 $DP 2>/dev/null; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1 during the start rule: stopped (the rerun decides again)"; kill -TERM -- -$DP 2>/dev/null; rm -f $START; exit 75
    fi
    sleep 10
  done
  wait $DP || { log "ABORT: the start rule failed ($(tail -n 1 $RUN/logs/decide_start_${SLURM_JOB_ID:-x}.log | cut -c1-300))"; exit 3; }
fi
[ -s $ST ] && [ -s $RUN/VARIANT.yaml ] || { log "ABORT: $ST or VARIANT.yaml missing after the start rule"; exit 3; }
log "start file: $(grep -E '^(START_(NAME|MODEL|RULE|REASON)|VARIANT|SHIFTS|SHIFTS_NOT_APPLIED)=' $ST | tr '\n' ' ' | cut -c1-900)"
STSHA=$(sha1sum < $ST | cut -c1-40)
if [ -s $RUN/START_USED.sha1 ]; then
  [ "$(cat $RUN/START_USED.sha1)" = "$STSHA" ] || { log "ABORT: $ST changed since the run's first start"; exit 4; }
fi
unset START_MODEL START_ADAPTER START_ADAPTER_SHA1 START_PARENT START_NAME VARIANT SHIFTS SHIFTS_NOT_APPLIED
source $ST
: "${START_MODEL:?START.env: START_MODEL unset}" "${VARIANT:?START.env: VARIANT unset}"
[ -s $START_MODEL/MERGE.json ] || { log "ABORT: start weights $START_MODEL/MERGE.json missing"; exit 5; }
for p in "$IMPL" "$HARN" "$POOL" "$RUN" "$START_MODEL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
# first start: quotas per (cell, class) from the pool's report, the variant and its shifts
Q=$RUN/QUOTAS.json
if [ ! -s $Q ]; then
  python3 $IMPL/scripts/quotas_pkb1.py --report $POOL/pool_report.json --variant $VARIANT --shift ${SHIFTS:-} ${SHIFTS_NOT_APPLIED:-} \
    --out $Q > $RUN/logs/quotas.log 2>&1 || { log "ABORT: quotas_pkb1.py failed ($(tail -1 $RUN/logs/quotas.log | cut -c1-300))"; exit 3; }
fi
log "quotas: $(python3 -c "import json; q=json.load(open('$Q')); print(q.get('cell_counts'), q.get('cell_fix_lrn'), 'shifts', q.get('shifts_applied'), 'not applied', q.get('not_applied'))" | cut -c1-900)"
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
[ -s $RUN/START_USED.sha1 ] || { echo "$STSHA" > $RUN/START_USED.sha1.tmp && mv $RUN/START_USED.sha1.tmp $RUN/START_USED.sha1 && cp $ST $RUN/START_USED.env; }
SM_BAD=$RUN/checks/start_model_${SLURM_JOB_ID:-x}.failed; rm -f $SM_BAD
if [ -s $START_MODEL.SHA1SUMS ]; then
  ( cd $START_MODEL && sha1sum -c --quiet $START_MODEL.SHA1SUMS > $RUN/checks/start_model_${SLURM_JOB_ID:-x}.log 2>&1 || touch $SM_BAD ) &
fi
if [ ! -f $RUN/adv_scale.json ] && [ ! -f $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ]; then
  cp $IMPL/configs/adv_scale_seed_pkb1.json $RUN/adv_scale.json.tmp && mv $RUN/adv_scale.json.tmp $RUN/adv_scale.json \
    || { log "ABORT: could not seed $RUN/adv_scale.json"; exit 5; }
  log "adv_scale.json seeded from $IMPL/configs/adv_scale_seed_pkb1.json (every cell self-seeded)"
fi
HOST=$(hostname -s); D0=$RUN/checks/d0_$HOST; HC=""
if [ ! -f $D0.ok ]; then
  setsid bash $IMPL/scripts/host_solver_check.sh $HARN $RUN/checks $T1C/stack $T1C/data/train.jsonl $P/t1c_d0_ok.py ${HOST_CHECK_FILES:-} \
    > $RUN/checks/host_check_${SLURM_JOB_ID:-x}.log 2>&1 &
  HC=$!
  log "host solver lines started on $HOST (pid $HC)"
fi
log "start: run $RUN, impl $IMPL, harness $HARN, kits $KIT $KIT3, pool $POOL ($(wc -l < $POOL/pool.jsonl) prefixes), start '${START_NAME:-?}' $START_MODEL, variant $VARIANT, resume from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)"
export DOPT_B1_9B_MODEL=$START_MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL DOPT_B1_9B_HARNESS=$HARN
export DOPT_B1_9B_FAMILIES="$FAMILIES" DOPT_B1_9B_CONFIG_NAME=b1_9b_pkb1 DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_mix1_pkb1 POOL_WAIT_MIN=0 POOL_DREL=orchard/project/dopt_b1_9b/pool_pkb1
export DOPT_B1_9B_T1PUB_STACK=$T1C/stack
export DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_CACHE=$RUN/fin_cache DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$SITE
export DOPT_PKB1_T3_KIT=$KIT3 DOPT_PKB1_T3_FIN_CACHE=$RUN/fin_cache_t3 DOPT_PKB1_QUOTAS=$Q
setsid bash $IMPL/scripts/b1_stage_9b.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; [ -n "$HC" ] && kill -TERM -- -$HC 2>/dev/null; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping at step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0) (resumable from the last checkpoint)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $D0.failed ]; then
    log "ABORT: host solver lines failed on $HOST: $(cat $D0.failed | cut -c1-300)"; stop_ep; exit 2
  fi
  if [ -e $SM_BAD ]; then
    log "ABORT: $START_MODEL fails $START_MODEL.SHA1SUMS"; stop_ep; exit 4
  fi
  # the think line: two updates in a row with think_budget above .15 (progress.jsonl, mode gpg_mix1_pkb1)
  if [ ! -e $RUN/STOP_REQUEST ] && [ -s $RUN/progress.jsonl ]; then
    TL=$(python3 -c "
import json, sys
xs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
xs = [x for x in xs if x.get('mode') == 'gpg_mix1_pkb1' and x.get('think_budget') is not None]
print('stop %s' % [(x['step'], round(x['think_budget'], 3)) for x in xs[-2:]] if len(xs) >= 2 and all(x['think_budget'] > 0.15 for x in xs[-2:]) else '')" $RUN/progress.jsonl 2>/dev/null)
    if [ -n "$TL" ]; then touch $RUN/STOP_REQUEST; log "think line: $TL; touched $RUN/STOP_REQUEST"; fi
  fi
  if [ ! -s $RUN/phase_times_u1.txt ] && [ "$(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge 1 ]; then
    python3 $IMPL/scripts/phase_times.py $RUN 1 > $RUN/phase_times_u1.tmp 2>&1 && mv $RUN/phase_times_u1.tmp $RUN/phase_times_u1.txt \
      && log "update 1 phase times: $(tr '\n' ';' < $RUN/phase_times_u1.txt | cut -c1-900)"
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "b1_stage_9b.sh ended rc=$rc at step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)"
exit $rc
