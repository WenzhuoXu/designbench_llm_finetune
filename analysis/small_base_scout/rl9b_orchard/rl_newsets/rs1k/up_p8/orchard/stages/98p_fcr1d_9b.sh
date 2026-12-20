#!/bin/bash
# 98p_fcr1d_9b: fcr1 resumed with impl_fcr1d (path stage 9; infra rule 8, coordinator 12-20 12:28): phase speed only, the
# method is unchanged. (1) The reference pass runs after the advantage / DAPO drop on the rows that enter the loss
# (impl_fcr1c ran it on every row before the drop: 1,681 rows for 372 trained in update 1). (2) The adapter-on first
# forward of each trainer start runs on 4 rows instead of the whole batch (967 s in update 1). (3) vLLM engine stats
# on (disable_log_stats false). impl_fcr1d = impl_fcr1c byte for byte except dopt_rl/trainer.py,
# configs/b1_9b_fcr1.yaml and MD5SUMS. Same run $R9/fcr1, draw, mode gpg_mix1_fcr1, stop rules and 98q; resumes from
# fcr1c's last checkpoint.
# Entry: after 98p_fcr1c_9b has ended with rc 0 (stages/98p_fcr1c_9b.done); otherwise nothing to do, exit 0.
#   - 98p_fcr1c ended by fcr1/STOP_REQUEST (DONE and STOP_REQUEST present): both moved aside to DONE.98p_fcr1c and
#     STOP_REQUEST.98p_fcr1c, a LOG.txt line says so, and the run resumes here (from its last checkpoint, or from the
#     start when impl_fcr1c checkpointed none)
#   - 98p_fcr1c ended by its own rule (DONE without STOP_REQUEST): nothing to do, exit 0
#   - a rerun of this stage (chain USR1, rc 75): DONE.98p_fcr1c present, DONE absent: resume from the last checkpoint
# Below: fcr1_prep/run_98p_fcr1.sh's body with IMPL=impl_fcr1d, ME=98p_fcr1d_9b (built by fcr1_prep/make_stage_fcr1d.py).
# run_98p_fcr1.sh: the body of stage 98p_fcr1_9b (path stage 9 = fcr1; coordinator 12-20 09:20; STAGE9_GEMINI.md sections 3
# and 5), started by stages/98p_fcr1_9b.sh once fcr1_prep/GO exists. Built by fcr1_prep/make_stage_fcr1.py from
# exr1_prep/run_98n_exr1.sh.
#   code     $R9/impl_fcr1 (= impl_exr1b with: flat windows everywhere (no trees); T3|improve leak-free class-basin return
#            (pkval.fcr1_t3_value: gate C(root) != C_0, converged fin_t3f only, 2e-4 tolerance, starts without a converged
#            C_0 finish skipped); T1pub|repair (H 6, early stop) and T3|repair pay only the feasibility crossing
#            w(c) (0.5 + 0.5 q_join) (reward fcr1x); T1pub|repair trains every turn with row weight 1 / L_i on PG and KL
#            (loss dopt_gpg_fcr1); violated-spec-set archive on T1pub|repair; E_c replay (LUFFY) on T3|improve and
#            T1pub|repair; symmetric S_cell / S_ref scale; DAPO drop of groups without return contrast; mini-batch 256;
#            q_table_fcr1.json; impl_fcr1/MD5SUMS)
#   draw     64 starts x 8 sessions an update by fcr1/QUOTAS.json (= fcr1_prep/QUOTAS_fcr1.json: T3|improve 24, T1pub|repair
#            20, T3|repair 7, T4|improve 8, T4|repair 5; no T1pub|improve, no T2pub)
#   pool     $R9/pool_pkb1 (sha1 in fcr1_prep/SPEC.env)
#   run dir  $R9/fcr1 (fresh LoRA r64 / a128 on START_MODEL, KL .05 low_var_kl to START_MODEL, lr 1e-5, token-mean)
#   start    fcr1/START.env (merged_pkb1g18)
# Stop: the progress rule (mode gpg_mix1_fcr1, window 6, v_hat of the members' first rows of fixed-pool starts, replay
# starts excluded), the think line (two updates above .15), or touch dopt_b1_9b/fcr1/STOP_REQUEST.
# Held-out: 98q_evalfcr1_9b. Phase times of update 1 in fcr1/phase_times_fcr1.txt.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
P=$R9/rs1_prep
PK=$R9/pkb1_prep
X=$R9/fcr1_prep
IMPL=$R9/impl_fcr1d
HARN=$R9/harness_rs1
POOL=$R9/pool_pkb1
RUN=$R9/fcr1
KIT=$R9/t4d1_prep/kit
SITE=$R9/t4d1_prep/site
KIT3=$PK/kit_t3
T1C=$R9/lab27/t1c
ME=98p_fcr1d_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
[ -e $CHAIN_DIR/stages/98p_fcr1c_9b.done ] || { log "stage 98p_fcr1c_9b has not ended with rc 0: nothing to resume"; exit 0; }
if [ -f $RUN/DONE ] && [ -f $RUN/STOP_REQUEST ] && [ ! -e $RUN/DONE.98p_fcr1c ]; then
  mv $RUN/STOP_REQUEST $RUN/STOP_REQUEST.98p_fcr1c && mv $RUN/DONE $RUN/DONE.98p_fcr1c \
    || { log "ABORT: could not move 98p_fcr1c's STOP_REQUEST / DONE aside"; exit 3; }
  echo "$(date '+%F %T') [b1] 98p_fcr1c_9b ended by STOP_REQUEST for the phase-speed fixes (ref after the drop, 4-row warm-up); resumed by 98p_fcr1d_9b with impl_fcr1d from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" >> $RUN/LOG.txt
  log "98p_fcr1c ended by STOP_REQUEST: DONE and STOP_REQUEST moved aside (*.98p_fcr1c); resuming with $IMPL"
  if [ ! -s $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ]; then   # no update under impl_fcr1c: nothing of its rollout carries over
    for f in rollout_cache adv_scale.json progress.jsonl exr1_replay fallback trigger.json; do [ -e $RUN/$f ] && mv $RUN/$f $RUN/$f.98p_fcr1c; done
    log "impl_fcr1c checkpointed no update: its rollout cache, adv_scale.json, progress.jsonl, exr1_replay, fallback, trigger.json moved aside (*.98p_fcr1c)"
  fi
fi
[ -f $RUN/DONE ] && { log "$RUN/DONE exists (fcr1 ended by its own rule): nothing to do"; exit 0; }
[ -e $RUN/DONE.98p_fcr1c ] || { log "fcr1c was not stopped by STOP_REQUEST for the phase-speed fixes: nothing to resume"; exit 0; }
[ -s $X/QUOTAS_fcr1.json ] || { log "ABORT: $X/QUOTAS_fcr1.json missing"; exit 3; }
source $X/SPEC.env
: "${POOL_SHA1:?SPEC.env: POOL_SHA1 unset}" "${FAMILIES:?SPEC.env: FAMILIES unset}"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
[ -s $IMPL/scripts/b1_stage_9b.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or fails its MD5SUMS"; exit 4; }
Y=$IMPL/configs/b1_9b_fcr1.yaml
grep -q '^    use_kl_loss: true' $Y && grep -q '^    kl_loss_coef: 0.05' $Y && grep -q '^  save_freq: 1' $Y \
  && grep -q '^    enable_sleep_mode: true' $Y && grep -q '^    enforce_eager: false' $Y && grep -q '^  adv_version: fcr1' $Y \
  && grep -q '^  dopt_flat_replay:' $Y && ! grep -q '^  dopt_cell_tree:' $Y && grep -q '^    ppo_mini_batch_size: 256 ' $Y && grep -q '^        DOPT_TXR1_DEFER: "1"' $Y \
  && grep -q '^  exr1: true' $Y && grep -q '^  fcr1_all_turns:' $Y && grep -q '^      loss_mode: dopt_gpg_fcr1 ' $Y && grep -q '^  dopt_families: \[T1pub, T3, T4\]' $Y \
  && [ -s $IMPL/configs/q_table_fcr1.json ] && [ -s $IMPL/configs/s_table_exr1.json ] \
  || { log "ABORT: $Y lacks KL 0.05 / save_freq 1 / sleep mode / enforce_eager false / adv_version fcr1 / flat replay without trees / mini-batch 256 / exr1 / fcr1_all_turns / dopt_gpg_fcr1 / [T1pub, T3, T4], or a table is missing"; exit 4; }
(cd $HARN && md5sum -c --quiet $P/HARNESS_RS1.md5) || { log "ABORT: $HARN fails rs1_prep/HARNESS_RS1.md5"; exit 4; }
(cd $KIT && md5sum -c --quiet KIT.md5) || { log "ABORT: $KIT fails KIT.md5"; exit 4; }
(cd $KIT3 && md5sum -c --quiet KIT_T3.md5) && [ "$(readlink -f $KIT3/fin_bundle/harness)" = "$(readlink -f $HARN)" ] \
  || { log "ABORT: $KIT3 fails KIT_T3.md5 or fin_bundle/harness is not $HARN"; exit 4; }
(cd $T1C && md5sum -c --quiet $P/T1PUB_STACK.md5) || { log "ABORT: the T1pub stack fails $P/T1PUB_STACK.md5"; exit 4; }
[ -s $POOL/pool.jsonl ] && [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] \
  || { log "ABORT: $POOL/pool.jsonl missing or its sha1 is not $POOL_SHA1"; exit 4; }
FPY=$W/dopt/solvers/bin/python_pinned
( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$HARN:$IMPL $FPY -c "import quadprog, fin_t4d1, dopt_rl.fin_worker, dopt_rl.t4val, dopt_rl.t3val, dopt_rl.pkval, dopt_rl.t1tree, dopt_rl.t2val, dopt_rl.harness_worker" \
  && cd $KIT3 && PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT3 $FPY -c "import fin_t3f, dopt.families" ) > /tmp/${ME}_fin_$$.log 2>&1 \
  || { log "ABORT: a finisher does not import under $FPY ($(tail -1 /tmp/${ME}_fin_$$.log | cut -c1-300))"; exit 6; }
mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache
find $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache -name '*.lock' -delete 2>/dev/null   # locks a stopped job left
ST=$RUN/START.env
[ -s $ST ] || { log "ABORT: $ST missing (written at the build: merged_pkb1g18)"; exit 3; }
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
  cp $X/QUOTAS_fcr1.json $Q.tmp && mv $Q.tmp $Q || { log "ABORT: could not place $Q"; exit 3; }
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
export DOPT_B1_9B_FAMILIES="$FAMILIES" DOPT_B1_9B_CONFIG_NAME=b1_9b_fcr1 DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_mix1_fcr1 POOL_WAIT_MIN=0 POOL_DREL=orchard/project/dopt_b1_9b/pool_pkb1
export DOPT_B1_9B_T1PUB_STACK=$T1C/stack
export DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_CACHE=$RUN/fin_cache DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$SITE
export DOPT_PKB1_T3_KIT=$KIT3 DOPT_PKB1_T3_FIN_CACHE=$RUN/fin_cache_t3 DOPT_PKB1_QUOTAS=$Q
# the first checkpoint under impl_fcr1d is the one after this step (written once; 0 when impl_fcr1c checkpointed none)
[ -s $RUN/FCR1D_FROM_STEP ] || { cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0; } > $RUN/FCR1D_FROM_STEP
C0=$(tr -dc 0-9 < $RUN/FCR1D_FROM_STEP); C0=${C0:-0}
export DOPT_T1P_SPEC_W=6 DOPT_T1P_SPEC_SLOTS=16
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
  # the think line: two updates in a row with think_budget above .15 (progress.jsonl, mode gpg_mix1_fcr1, one per step)
  if [ ! -e $RUN/STOP_REQUEST ] && [ -s $RUN/progress.jsonl ]; then
    TL=$(python3 -c "
import json, sys
xs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
xs = [x for x in xs if x.get('mode') == 'gpg_mix1_fcr1' and x.get('think_budget') is not None]
xs = sorted({x['step']: x for x in xs}.values(), key=lambda x: x['step'])   # one line per step (the last)
print('stop %s' % [(x['step'], round(x['think_budget'], 3)) for x in xs[-2:]] if len(xs) >= 2 and all(x['think_budget'] > 0.15 for x in xs[-2:]) else '')" $RUN/progress.jsonl 2>/dev/null)
    if [ -n "$TL" ]; then touch $RUN/STOP_REQUEST; log "think line: $TL; touched $RUN/STOP_REQUEST"; fi
  fi
  if [ ! -s $RUN/phase_times_fcr1d.txt ] && [ "$(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $((C0 + 1)) ]; then
    python3 $IMPL/scripts/phase_times.py $RUN $((C0 + 1)) > $RUN/phase_times_fcr1d.tmp 2>&1 && mv $RUN/phase_times_fcr1d.tmp $RUN/phase_times_fcr1d.txt \
      && log "update $((C0 + 1)) (first under impl_fcr1d) phase times: $(tr '\n' ';' < $RUN/phase_times_fcr1d.txt | cut -c1-900)"
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "b1_stage_9b.sh ended rc=$rc at step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)"
exit $rc
