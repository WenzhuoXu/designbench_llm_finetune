#!/bin/bash
# 98l_txr1c_9b: txr1 resumed with impl_txr1c (coordinator 12-18 00:00: fixes from the stage-7 code review,
# analysis/training_path_20261215/STAGE7_CODE_REVIEW_gemini.md items 1-9). impl_txr1c = impl_txr1b with: one optimizer step
# an update (ppo_mini_batch_size 224 = 1,792 rows), archive cells keyed by class with remaining >= L1 + L2, tree group
# membership by physical validity of every row of a segment, per-depth length baseline, per-segment turn weights, the
# segment value read from the row stamped first, impl_pkb1's flat group rule, and the failure-path fixes; progress mode
# gpg_mix1_txr1c (its windows count from the first update under impl_txr1c). The same run $R9/txr1 continues from its
# last checkpoint (LoRA, Adam, sampler, archive with the new keys).
# Entry: after 98l_txr1b_9b has ended with rc 0 (stages/98l_txr1b_9b.done); otherwise nothing to do, exit 0.
#   - 98l_txr1b ended by txr1/STOP_REQUEST (DONE and STOP_REQUEST present): both moved aside to DONE.98l_txr1b and
#     STOP_REQUEST.98l_txr1b, a LOG.txt line says so, and the run resumes here
#   - 98l_txr1b ended by its own rule (DONE without STOP_REQUEST): nothing to do, exit 0
#   - a rerun of this stage (chain USR1, rc 75): DONE.98l_txr1b present, DONE absent: resume from the last checkpoint
# Stop: the progress rule (mode gpg_mix1_txr1c), the think line, or touch dopt_b1_9b/txr1/STOP_REQUEST (again).
# Held-out: 98m_evaltxr1_9b.
# Below: 98l_txr1_9b.sh's body with IMPL=impl_txr1c and ME=98l_txr1c_9b; think line per step; phase times of the
# first update under impl_txr1c in txr1/phase_times_txr1c.txt.
# 98l_txr1_9b: path stage 7 = txr1, T1pub search-tree RL beside pkb1's T4 / T3 cells (coordinator 12-17 23:00;
# analysis/training_path_20261215/STAGE7_GEMINI.md 2.1-2.6 and 4 with the amendments of PATH.md block "Stage 7 (txr1),
# settled 12-17 23:00"; page PAGE_rs1k.md section 21).
#   code     $R9/impl_txr1 (= impl_pkb1 + T1pub starts as 4 x 2 prefix-sharing trees, trunk 3 calls, leaves 3 calls, all
#            six turns trained, trunk turns x 1/3, leaf turns x 1/6; leaf value through the one-pass operator (each
#            continuous parameter once, x0.8 / x1.25, first improvement, M fixed; own cache <run>/op1p_cache); repair join
#            in dopt/score.py's q form with record levels (configs/q_table_txr1.json); archive of (circuit, M) learner
#            starts; soft overlong term 0 at 6,400 to -0.1 at 8,000 think tokens on every row; no experience replay;
#            T4 / T3 cells as impl_pkb1; impl_txr1/MD5SUMS)
#   draw     64 starts x 8 sessions an update (a T1pub start: the 4 even sessions each run one trunk and its 2 leaves):
#            T1pub|improve 20, T1pub|repair 12, T4|improve 12, T3|improve 8, T3|repair 7, T4|repair 5 (txr1/QUOTAS.json,
#            scripts/quotas_txr1.py); fixed / learner half and half
#   pool     $R9/pool_pkb1 (reused, sha1 in pkb1_prep/SPEC.env); kits as 98j
#   run dir  $R9/txr1 (fresh LoRA r64 / a128, KL .05 low_var_kl to START_MODEL, lr 1e-5, token-mean)
#   start    $R9/merged_pkb1g18 = pkb1 step 18 merged on merged_imp1g17 (txr1_prep/merge_pkb1g18.sh; this script waits
#            for txr1_prep/merge_pkb1g18.ok)
# Stop: the progress rule (mode gpg_mix1_txr1, window 6, v_hat of fresh leaves / first rows of fixed-pool starts), the
# think line (progress.jsonl think_budget above .15 on two updates in a row: this script touches STOP_REQUEST), or touch
# dopt_b1_9b/txr1/STOP_REQUEST. Held-out: 98m_evaltxr1_9b.
# Exit codes as 98j; 3 also: the start weights never appeared or the quotas failed.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
P=$R9/rs1_prep
PK=$R9/pkb1_prep
TX=$R9/txr1_prep
IMPL=$R9/impl_txr1c
HARN=$R9/harness_rs1
POOL=$R9/pool_pkb1
RUN=$R9/txr1
KIT=$R9/t4d1_prep/kit
SITE=$R9/t4d1_prep/site
KIT3=$PK/kit_t3
T1C=$R9/lab27/t1c
ME=98l_txr1c_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
[ -e $CHAIN_DIR/stages/98l_txr1b_9b.done ] || { log "stage 98l_txr1b_9b has not ended with rc 0: nothing to resume"; exit 0; }
if [ -f $RUN/DONE ] && [ -f $RUN/STOP_REQUEST ] && [ ! -e $RUN/DONE.98l_txr1b ]; then
  mv $RUN/STOP_REQUEST $RUN/STOP_REQUEST.98l_txr1b && mv $RUN/DONE $RUN/DONE.98l_txr1b \
    || { log "ABORT: could not move 98l's STOP_REQUEST / DONE aside"; exit 3; }
  echo "$(date '+%F %T') [b1] 98l_txr1b_9b ended by STOP_REQUEST for the impl change (code review, coordinator 12-18 00:00); resumed by 98l_txr1c_9b with impl_txr1c from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" >> $RUN/LOG.txt
  log "98l_txr1b ended by STOP_REQUEST: DONE and STOP_REQUEST moved aside (*.98l_txr1b); resuming with $IMPL"
fi
[ -f $RUN/DONE ] && { log "$RUN/DONE exists (txr1 ended by its own rule): nothing to do"; exit 0; }
[ -e $RUN/DONE.98l_txr1b ] || { log "txr1 was not stopped by STOP_REQUEST for the impl change: nothing to resume"; exit 0; }
[ -s $RUN/START.env ] && [ -s $RUN/START_USED.sha1 ] && [ -s $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ] \
  || { log "ABORT: a resume needs $RUN/START.env, START_USED.sha1 and a checkpoint"; exit 3; }
source $PK/SPEC.env
: "${POOL_SHA1:?SPEC.env: POOL_SHA1 unset}" "${FAMILIES:?SPEC.env: FAMILIES unset}"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
# the start weights: merged by txr1_prep/merge_pkb1g18.sh (CPU); wait, resumable on a chain USR1
if [ ! -e $TX/merge_pkb1g18.ok ]; then
  log "waiting for $TX/merge_pkb1g18.ok (merged_pkb1g18 not written yet)"
  for i in $(seq 1 240); do
    [ -e $TX/merge_pkb1g18.ok ] && break
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1 while waiting for the start weights: stopped (resumable)"; ub_fix_marker $ME; rm -f $START; ub_fix_marker $ME; exit 75
    fi
    sleep 30
  done
  [ -e $TX/merge_pkb1g18.ok ] || { log "ABORT: $TX/merge_pkb1g18.ok absent after 2 h"; rm -f $START; exit 3; }
  log "$TX/merge_pkb1g18.ok present"
fi
[ -s $IMPL/scripts/b1_stage_9b.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or fails its MD5SUMS"; exit 4; }
Y=$IMPL/configs/b1_9b_txr1.yaml
grep -q '^    use_kl_loss: true' $Y && grep -q '^    kl_loss_coef: 0.05' $Y && grep -q '^  save_freq: 1' $Y \
  && grep -q '^    enable_sleep_mode: true' $Y && grep -q '^    enforce_eager: false' $Y && grep -q '^  adv_version: txr1' $Y \
  && grep -q '^  dopt_cell_tree:' $Y && grep -q '^    ppo_mini_batch_size: 224 ' $Y \
  || { log "ABORT: $Y lacks KL 0.05 / save_freq 1 / sleep mode / enforce_eager false / adv_version txr1 / dopt_cell_tree"; exit 4; }
(cd $HARN && md5sum -c --quiet $P/HARNESS_RS1.md5) || { log "ABORT: $HARN fails rs1_prep/HARNESS_RS1.md5"; exit 4; }
(cd $KIT && md5sum -c --quiet KIT.md5) || { log "ABORT: $KIT fails KIT.md5"; exit 4; }
(cd $KIT3 && md5sum -c --quiet KIT_T3.md5) && [ "$(readlink -f $KIT3/fin_bundle/harness)" = "$(readlink -f $HARN)" ] \
  || { log "ABORT: $KIT3 fails KIT_T3.md5 or fin_bundle/harness is not $HARN"; exit 4; }
(cd $T1C && md5sum -c --quiet $P/T1PUB_STACK.md5) || { log "ABORT: the T1pub stack fails $P/T1PUB_STACK.md5"; exit 4; }
[ -s $POOL/pool.jsonl ] && [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] \
  || { log "ABORT: $POOL/pool.jsonl missing or its sha1 is not $POOL_SHA1"; exit 4; }
FPY=$W/dopt/solvers/bin/python_pinned
( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$HARN:$IMPL $FPY -c "import quadprog, fin_t4d1, dopt_rl.fin_worker, dopt_rl.t4val, dopt_rl.t3val, dopt_rl.pkval, dopt_rl.t1tree, dopt_rl.harness_worker" \
  && cd $KIT3 && PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT3 $FPY -c "import fin_t3f, dopt.families" ) > /tmp/${ME}_fin_$$.log 2>&1 \
  || { log "ABORT: a finisher does not import under $FPY ($(tail -1 /tmp/${ME}_fin_$$.log | cut -c1-300))"; exit 6; }
mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache
find $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache -name '*.lock' -delete 2>/dev/null   # locks a stopped job left
ST=$RUN/START.env
if [ ! -s $ST ]; then
  [ -s $R9/merged_pkb1g18/MERGE.json ] && [ -s $R9/merged_pkb1g18.SHA1SUMS ] \
    || { log "ABORT: $R9/merged_pkb1g18 incomplete"; exit 3; }
  printf '%s\n' "START_NAME=pkb1g18" "START_MODEL=$R9/merged_pkb1g18" \
    "START_PARENT=$R9/merged_imp1g17" "START_ADAPTER=$R9/pkb1_eval/adapter_step18" \
    "START_REASON=coordinator 12-17 23:00: stage 7 starts merged_pkb1g18" > $ST.tmp && mv $ST.tmp $ST
fi
STSHA=$(sha1sum < $ST | cut -c1-40)
if [ -s $RUN/START_USED.sha1 ]; then
  [ "$(cat $RUN/START_USED.sha1)" = "$STSHA" ] || { log "ABORT: $ST changed since the run's first start"; exit 4; }
fi
unset START_MODEL START_NAME
source $ST
: "${START_MODEL:?START.env: START_MODEL unset}"
[ -s $START_MODEL/MERGE.json ] || { log "ABORT: start weights $START_MODEL/MERGE.json missing"; exit 5; }
for p in "$IMPL" "$HARN" "$POOL" "$RUN" "$START_MODEL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
Q=$RUN/QUOTAS.json
if [ ! -s $Q ]; then
  python3 $IMPL/scripts/quotas_txr1.py --report $POOL/pool_report.json --out $Q > $RUN/logs/quotas.log 2>&1 \
    || { log "ABORT: quotas_txr1.py failed ($(tail -1 $RUN/logs/quotas.log | cut -c1-300))"; exit 3; }
fi
log "quotas: $(python3 -c "import json; q=json.load(open('$Q')); print(q.get('cell_counts'), q.get('cell_fix_lrn'))" | cut -c1-900)"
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
  log "adv_scale.json seeded empty (every cell self-seeded)"
fi
HOST=$(hostname -s); D0=$RUN/checks/d0_$HOST; HC=""
if [ ! -f $D0.ok ]; then
  setsid bash $IMPL/scripts/host_solver_check.sh $HARN $RUN/checks $T1C/stack $T1C/data/train.jsonl $P/t1c_d0_ok.py ${HOST_CHECK_FILES:-} \
    > $RUN/checks/host_check_${SLURM_JOB_ID:-x}.log 2>&1 &
  HC=$!
  log "host solver lines started on $HOST (pid $HC)"
fi
log "start: run $RUN, impl $IMPL, harness $HARN, pool $POOL ($(wc -l < $POOL/pool.jsonl) prefixes), start '${START_NAME:-?}' $START_MODEL, resume from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)"
export DOPT_B1_9B_MODEL=$START_MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL DOPT_B1_9B_HARNESS=$HARN
export DOPT_B1_9B_FAMILIES="$FAMILIES" DOPT_B1_9B_CONFIG_NAME=b1_9b_txr1 DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_mix1_txr1c POOL_WAIT_MIN=0 POOL_DREL=orchard/project/dopt_b1_9b/pool_pkb1
export DOPT_B1_9B_T1PUB_STACK=$T1C/stack
export DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_CACHE=$RUN/fin_cache DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$SITE
export DOPT_PKB1_T3_KIT=$KIT3 DOPT_PKB1_T3_FIN_CACHE=$RUN/fin_cache_t3 DOPT_PKB1_QUOTAS=$Q
# the first checkpoint under impl_txr1c is the one after this step (written once)
[ -s $RUN/TXR1C_FROM_STEP ] || cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt > $RUN/TXR1C_FROM_STEP
C0=$(tr -dc 0-9 < $RUN/TXR1C_FROM_STEP)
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
  # the think line: two updates in a row with think_budget above .15 (progress.jsonl, mode gpg_mix1_txr1c, one per step)
  if [ ! -e $RUN/STOP_REQUEST ] && [ -s $RUN/progress.jsonl ]; then
    TL=$(python3 -c "
import json, sys
xs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
xs = [x for x in xs if x.get('mode') == 'gpg_mix1_txr1c' and x.get('think_budget') is not None]
xs = sorted({x['step']: x for x in xs}.values(), key=lambda x: x['step'])   # one line per step (the last)
print('stop %s' % [(x['step'], round(x['think_budget'], 3)) for x in xs[-2:]] if len(xs) >= 2 and all(x['think_budget'] > 0.15 for x in xs[-2:]) else '')" $RUN/progress.jsonl 2>/dev/null)
    if [ -n "$TL" ]; then touch $RUN/STOP_REQUEST; log "think line: $TL; touched $RUN/STOP_REQUEST"; fi
  fi
  if [ ! -s $RUN/phase_times_txr1c.txt ] && [ "$(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $((C0 + 1)) ]; then
    python3 $IMPL/scripts/phase_times.py $RUN $((C0 + 1)) > $RUN/phase_times_txr1c.tmp 2>&1 && mv $RUN/phase_times_txr1c.tmp $RUN/phase_times_txr1c.txt \
      && log "update $((C0 + 1)) (first under impl_txr1c) phase times: $(tr '\n' ';' < $RUN/phase_times_txr1c.txt | cut -c1-900)"
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "b1_stage_9b.sh ended rc=$rc at step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)"
exit $rc
