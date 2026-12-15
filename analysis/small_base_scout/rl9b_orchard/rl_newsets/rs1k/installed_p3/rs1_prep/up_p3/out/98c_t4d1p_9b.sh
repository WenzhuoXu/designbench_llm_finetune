#!/bin/bash
# 98c_t4d1p_9b = path stage 3 (analysis/training_path_20261215/PATH.md; coordinator 12-15 09:30): t4d1 as a new run from
# the path's start, behind rs1k2 (98a) and its measurement (98b). Stage 96's method unchanged (header below): impl_t4d1,
# harness_rs1, kit, pool_t4d1, SPEC.env, KL 0.05 to the run's own merged start, fresh LoRA r64, the flat-progress rule
# with stage 96's window (DOPT_B1_PR_WINDOW=12: first decision at update 36), stop file t4d1p/STOP_REQUEST (the think
# line is applied through it, as for t4d1c). Differences from 96, nothing else:
#   run dir    dopt_b1_9b/t4d1p, a new run from update 0 (no continuation marker, no DONE rename)
#   start      decided by the stage from files at its first start: t4d1p_prep/decide_start_t4d1p.sh writes
#              t4d1p/START.env = the rs1k2 checkpoint its flat-progress rule stopped at, merged into
#              dopt_b1_9b/merged_rs1k2g<N> (MERGE.json, SHA1SUMS); or dopt_b1_9b/merged_lab27s8 when rs1k2 was ended
#              otherwise, stage 98b did not complete, T1pub (a) of rs1k2 - lab27 step 8 is below 0, or a held-out
#              think-budget rate of rs1k2 is above .15. Which start and why: the stage log, t4d1p/LOG.txt,
#              t4d1p/START_USED.env (START_RULE, START_REASON), t4d1p/START_RULE.json.
#   quotas     t4d1c/QUOTAS.json copied (same pool sha1; the counts of record)
#   fin_cache  seeded from t4d1c/fin_cache (finishes keyed by problem and design), as 91 seeded from t4d1
#   files      t4d1p_prep/MD5SUMS_stage_p checked at start
# Held-out: 98d_evalt4d1p_9b. Stop: the progress rule, or touch dopt_b1_9b/t4d1p/STOP_REQUEST.
# Boundary: chain USR1 -> exit 75 at any point (during the start rule too); the rerun resumes from the last checkpoint.
# Further exit codes: 3 stage 98a neither stopped nor failed, or the start rule failed (4 / 5 of decide_start_t4d1p.sh
# in its log); 4 MD5SUMS_stage_p.
# recovery 12-14: continues from global_step_17, not 18 (step 18 was lost with /project/community on 12-14 and is not on Drive): FROM=18 -> FROM=17; where the header below says step 18, read step 17. Nothing else is changed.
# 96_t4d1c2_9b = the continuation of 91_t4d1c_9b (header below) from its step-18 checkpoint, in the same run
# directory dopt_b1_9b/t4d1c (coordinator 12-14 10:25). veRL resumes from ckpt_gpg/global_step_18 (LoRA, Adam state,
# data.pt with the sampler; resume_mode auto), with the run's adv_scale.json, fin_cache, QUOTAS.json and
# progress.jsonl as stage 91 left them: no fresh LoRA, and the 18 updates already run are the rule's first 18.
# Differences from 91, nothing else:
#   progress window   DOPT_B1_PR_WINDOW=12 updates (12 x 256 = 3,072 sessions = cap1's window of 6 updates x 512
#                     sessions), so the first decision comes at update 36 (stage 91's window of 6 gave 18)
#   DONE              stage 91's stop wrote t4d1c/DONE, on which b1_stage_9b.sh exits at once. At the
#                     continuation's first start it is renamed DONE_step18 and t4d1c/CONT_FROM (holding 18) is
#                     written; from then on DONE means the continuation has stopped.
# Held-out: 97_evalt4d1c2_9b. Stop: the progress rule, or touch dopt_b1_9b/t4d1c/STOP_REQUEST.
# Further exit code 3: the run is not at its step-18 stop at the continuation's first start.
# 91_t4d1c_9b = stage 89 (t4d1, header below) started from cs3 instead of rs1 step 8 (coordinator 12-14 07:05: rs1
# step 8 reaches the think budget on .194 of held-out T4 decisions, cs3 .077; a start beyond the .15 stop line is not a
# start). Differences from 89, nothing else: run dir dopt_b1_9b/t4d1c; start file t4d1_prep/START_cs3.env (written at
# install: START_NAME=cs3, START_MODEL=merged_run3), so the start rule is not run; the stopped rs1-start run's
# finisher cache (t4d1/fin_cache, keyed by problem and design) is copied into the new run directory at the first
# start. Same impl_t4d1, harness_rs1, kit, pool_t4d1, SPEC.env, quota formulas and stop rule. Held-out: 92_evalt4d1c_9b.
# Stop: the progress rule, or touch dopt_b1_9b/t4d1c/STOP_REQUEST.
# Chain stage (dopt_sft/chain_v3.sh): 9B RL t4d1 = T4 discrete choices paid by the finished value of each feasible class
# the model reaches (analysis/b27_eval_20261207/PLAN_t4disc_20261214.md: r2 section 4 as amended by A1-A10), after rs1
# (87) and its held-out measurement (88). T4 v4.2 (ThermalEnvR2) only; prompt unchanged.
# Machinery = rs1's (87_rs1_9b.sh; veRL 4f8f090a in envs/verl): 64 start states x 4 own siblings per update, window
# 2 charged calls (K_T4), only each session's first reply is trained (its return = the finished-class gains of the
# designs descending from it; repair starts: rs1's reward over the same lineage), estimator g, dopt_gpg, KL 0.05 to the
# start model, fresh LoRA r64 / alpha 128 on the start weights, lr 1e-5, one optimizer step per update, bypass_mode
# true, four TP1 vLLM replicas with sleep mode (every GPU generates, then every GPU trains), checkpoint every update
# (each backed up to gdrive:dopt_backup/orchard/project/dopt_b1_9b/t4d1), resume_mode auto. The class finishes
# (fin_t4 hw, the stdeval session's kit) run in the harness workers' finisher children on this node's CPU cores during
# generation; results are cached in t4d1/fin_cache (one file per problem and design).
# Length: no fixed number of updates; the standing flat-progress rule ends the stage (scripts/progress_rule.py, window
# 6: first decision after 18 updates) on the fixed-pool first replies' finished-class return; then DONE.
#   code      $R9/impl_t4d1 (MD5SUMS checked)          harness  $R9/harness_rs1 (rs1_prep/HARNESS_RS1.md5 checked)
#   kit       t4d1_prep/kit (KIT.md5 checked): the stdeval session's fin_t4d1.py, t4d1_score.py and fin_t4.py, unchanged;
#             quadprog for the bundle python in t4d1_prep/site
#   pool      $R9/pool_t4d1 (scripts/make_pool_t4d1.py at install; sha1 in SPEC.env)
#   start     t4d1_prep/START.env, written here at the first start by write_start_t4d1.sh (the plan's start rule: cs3
#             unless rs1's held-out episodes pass the both-standard-errors rule; CPU scoring on this node, GPUs idle
#             for those minutes). Its sha1 is kept in t4d1/START_USED.sha1; a later start with another file exits 4.
#   quotas    t4d1/QUOTAS.json, written at the first start by scripts/quotas_t4d1.py (r2 1.4's formulas on the pool
#             report and rs1's T4|repair contrast lines)
#   run dir   $R9/t4d1; adv_scale.json seeded from impl_t4d1/configs/adv_scale_seed_t4d1.json (T4|repair = rs1's seed;
#             T4|improve takes its own range of the first update with 12 contrast rows)
# Boundary: chain USR1 -> the trainer is stopped (usr1_boundary.sh) and the stage exits 75; the successor job reruns it
# and veRL resumes from the last checkpoint. Per-host solver lines (scripts/host_solver_check.sh) as in stage 87.
# After update 1 the phase times are written to t4d1/phase_times_u1.txt (scripts/phase_times.py).
# Stop: the progress rule, or touch $R9/t4d1/STOP_REQUEST.
# Exit codes: b1_stage_9b.sh's (0 finished, 5 pool / weights / seed missing, 6 registry or veRL env, 7 trainer failed,
# 75 time limit); 2 SPEC.env / usr1_boundary.sh missing or host solver lines failed; 3 rs1 not stopped, GPUs not free,
# start rule or quotas failed; 4 impl / harness / kit md5, pool or start sha1; 6 the finisher does not import.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
P=$R9/t4d1_prep
PP=$R9/t4d1p_prep
IMPL=$R9/impl_t4d1
HARN=$R9/harness_rs1
POOL=$R9/pool_t4d1
RUN=$R9/t4d1p
KIT=$P/kit
SITE=$P/site
ME=98c_t4d1p_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
[ -f $RUN/DONE ] && { log "$RUN/DONE exists: nothing to do"; exit 0; }
[ -s $P/SPEC.env ] || { log "ABORT: $P/SPEC.env missing (written at install)"; exit 2; }
source $P/SPEC.env
: "${POOL_SHA1:?SPEC.env: POOL_SHA1 unset}" "${K_T4:?SPEC.env: K_T4 unset}"
(cd $PP && md5sum -c --quiet MD5SUMS_stage_p) || { log "ABORT: $PP fails MD5SUMS_stage_p"; exit 4; }
[ -e $R9/rs1k2/DONE ] || [ -e $CHAIN_DIR/stages/98a_rs1k2_9b.failed ] \
  || { log "ABORT: stage 98a (rs1k2) has neither stopped ($R9/rs1k2/DONE) nor failed"; exit 3; }
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
[ -s $IMPL/scripts/b1_stage_9b.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or fails its MD5SUMS"; exit 4; }
Y=$IMPL/configs/b1_9b_t4d1.yaml
grep -q '^    use_kl_loss: true' $Y && grep -q '^    kl_loss_coef: 0.05' $Y && grep -q '^  save_freq: 1' $Y \
  && grep -q '^    enable_sleep_mode: true' $Y && grep -q '^    enforce_eager: false' $Y \
  || { log "ABORT: $Y lacks KL 0.05 / save_freq 1 / sleep mode / enforce_eager false"; exit 4; }
grep -q "\"T4|improve\": \[$K_T4, $((K_T4 + 1))\]" $IMPL/configs/agent_loops_9b_t4d1.yaml \
  || { log "ABORT: agent_loops_9b_t4d1.yaml's T4|improve window is not [$K_T4, $((K_T4 + 1))] (SPEC.env K_T4)"; exit 4; }
(cd $HARN && md5sum -c --quiet $R9/rs1_prep/HARNESS_RS1.md5) || { log "ABORT: $HARN fails rs1_prep/HARNESS_RS1.md5"; exit 4; }
(cd $KIT && md5sum -c --quiet KIT.md5) || { log "ABORT: $KIT fails KIT.md5"; exit 4; }
[ -s $POOL/pool.jsonl ] && [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] \
  || { log "ABORT: $POOL/pool.jsonl missing or its sha1 is not $POOL_SHA1"; exit 4; }
FPY=$W/dopt/solvers/bin/python_pinned
( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$HARN:$IMPL $FPY -c "import quadprog, fin_t4d1, dopt_rl.fin_worker, dopt_rl.t4val" ) > /tmp/${ME}_fin_$$.log 2>&1 \
  || { log "ABORT: the finisher does not import under $FPY ($(tail -1 /tmp/${ME}_fin_$$.log | cut -c1-300))"; exit 6; }
mkdir -p $RUN
if [ ! -d $RUN/fin_cache ] && [ -e $R9/t4d1c/DONE ] && [ -d $R9/t4d1c/fin_cache ]; then   # first start: the stopped run's finishes
  rm -rf $RUN/fin_cache.tmp
  cp -r $R9/t4d1c/fin_cache $RUN/fin_cache.tmp && find $RUN/fin_cache.tmp \( -name '*.lock' -o -name '*.tmp*' \) -delete \
    && mv $RUN/fin_cache.tmp $RUN/fin_cache && log "fin_cache: $(find $RUN/fin_cache -type f | wc -l) finishes copied from $R9/t4d1c/fin_cache" \
    || { rm -rf $RUN/fin_cache.tmp; log "fin_cache: copy from $R9/t4d1c/fin_cache failed; the run starts with an empty cache"; }
fi
mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache
find $RUN/fin_cache -name '*.lock' -delete 2>/dev/null   # locks of finishes a stopped job left (no finisher runs yet)
# first start: the path's start rule (CPU, this node; t4d1p_prep/decide_start_t4d1p.sh) writes $RUN/START.env
ST=$RUN/START.env
if [ ! -s $ST ]; then
  log "start rule: decide_start_t4d1p.sh (rs1k2's stop line, stage 98b's files; a checkpoint start is merged into $R9/merged_rs1k2g<N>)"
  setsid bash $PP/decide_start_t4d1p.sh $RUN > $RUN/logs/decide_start_${SLURM_JOB_ID:-x}.log 2>&1 &
  DP=$!
  while kill -0 $DP 2>/dev/null; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1 during the start rule: stopped (the rerun decides again)"; kill -TERM -- -$DP 2>/dev/null; rm -f $START; exit 75
    fi
    sleep 10
  done
  wait $DP || { log "ABORT: the start rule failed ($(tail -n 1 $RUN/logs/decide_start_${SLURM_JOB_ID:-x}.log | cut -c1-300))"; exit 3; }
fi
[ -s $ST ] || { log "ABORT: $ST missing after the start rule"; exit 3; }
log "start file: $(grep -E '^START_(NAME|MODEL|RULE|REASON)=' $ST | tr '\n' ' ' | cut -c1-700)"
STSHA=$(sha1sum < $ST | cut -c1-40)
if [ -s $RUN/START_USED.sha1 ]; then
  [ "$(cat $RUN/START_USED.sha1)" = "$STSHA" ] || { log "ABORT: $ST changed since the run's first start"; exit 4; }
fi
MS=$(bash $P/merge_start_t4d1.sh $ST $RUN/logs/merge_$(hostname -s)_${SLURM_JOB_ID:-x}.log) || { log "$MS"; exit 5; }
unset START_MODEL START_ADAPTER START_ADAPTER_SHA1 START_PARENT START_NAME
source $ST
for p in "$IMPL" "$HARN" "$POOL" "$RUN" "$START_MODEL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
# first start: quotas per draw key (r2 1.4's formulas on this pool; p_contrast,rep from rs1's log)
Q=$RUN/QUOTAS.json
if [ ! -s $Q ]; then   # t4d1c's quotas: the same pool, the counts of record (rs1's contrast lines went with the storage loss)
  python3 -c "import json,sys; q=json.load(open(sys.argv[1])); assert q['inputs']['pool_sha1'] == sys.argv[2], q['inputs']['pool_sha1']" \
    $R9/t4d1c/QUOTAS.json $POOL_SHA1 > $RUN/logs/quotas.log 2>&1 && cp $R9/t4d1c/QUOTAS.json $Q.tmp && mv $Q.tmp $Q \
    || { log "ABORT: $R9/t4d1c/QUOTAS.json missing or not of pool $POOL_SHA1 ($(tail -1 $RUN/logs/quotas.log | cut -c1-300))"; exit 3; }
fi
log "quotas: $(python3 -c "import json; q=json.load(open('$Q')); print(q['cell_counts'], q['cell_fix_lrn'], {k: q['inputs'][k] for k in ('r_rep','share_post','p_contrast_rep','p_contrast_post','n_rep','n_post')})")"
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
  cp $IMPL/configs/adv_scale_seed_t4d1.json $RUN/adv_scale.json.tmp && mv $RUN/adv_scale.json.tmp $RUN/adv_scale.json \
    || { log "ABORT: could not seed $RUN/adv_scale.json"; exit 5; }
  log "adv_scale.json seeded from $IMPL/configs/adv_scale_seed_t4d1.json"
fi
HOST=$(hostname -s); D0=$RUN/checks/d0_$HOST; HC=""
if [ ! -f $D0.ok ]; then
  setsid bash $IMPL/scripts/host_solver_check.sh $HARN $RUN/checks none none none ${POOL_TRAIN%%:*} \
    > $RUN/checks/host_check_${SLURM_JOB_ID:-x}.log 2>&1 &
  HC=$!
  log "host solver lines started on $HOST (pid $HC)"
fi
log "start: run $RUN, impl $IMPL, harness $HARN, kit $KIT, pool $POOL ($(wc -l < $POOL/pool.jsonl) prefixes), start '${START_NAME:-?}' $START_MODEL"
export DOPT_B1_9B_MODEL=$START_MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL DOPT_B1_9B_HARNESS=$HARN
export DOPT_B1_9B_FAMILIES="T4" DOPT_B1_9B_CONFIG_NAME=b1_9b_t4d1 DOPT_B1_PR_WINDOW=12 DOPT_B1_PR_MODE= POOL_WAIT_MIN=0 POOL_DREL=orchard/project/dopt_b1_9b/pool_t4d1
export DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_CACHE=$RUN/fin_cache DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$SITE DOPT_T4D1_QUOTAS=$Q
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
