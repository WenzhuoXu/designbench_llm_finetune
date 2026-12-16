#!/bin/bash
# 98h_imp1d_9b: imp1 resumed with impl_imp1d (coordinator 12-16 16:40). The same run $R9/imp1 continues from its last
# checkpoint (LoRA, optimizer and sampler state, progress records and window, adv_scale.json, START.env: same start model
# and KL reference) with impl_imp1d = impl_imp1c + the lsv1 local searches outside the harness step (dopt_rl/lsearch.py
# spawn / --one with a node-wide slot cap, harness_worker.py op_step "pending" + op_rewards, agent_loop.py awaits the
# cache files with asyncio; configs/b1_9b.yaml DOPT_LS_ASYNC=1, DOPT_LS_SLOTS=40, DOPT_LS_SEED + imp1d_prep/lsearch_cache).
# Same reward, cache keys, cells, draw, pool, KL, lr, estimator, progress rule.
# Entry: after 98h_imp1_9b has ended with rc 0 (stages/98h_imp1_9b.done); otherwise nothing to do, exit 0.
#   - 98h ended by imp1/STOP_REQUEST (DONE and STOP_REQUEST present): both are moved aside to DONE.98h_imp1 and
#     STOP_REQUEST.98h_imp1 (98h has ended and does not run again; the launcher's STOP path writes DONE and the line
#     "B1 finished by the progress rule" for a request stop too), a LOG.txt line says so, and the run resumes here
#     (START.env, START_USED.sha1 and a checkpoint required; the start rule and the adv_scale seeding are not rerun).
#   - 98h ended by the progress rule (DONE without STOP_REQUEST): nothing to do, exit 0.
#   - a rerun of this stage (chain USR1, rc 75): DONE.98h_imp1 present, DONE absent: resume from the last checkpoint.
# Stop: the progress rule, or touch dopt_b1_9b/imp1/STOP_REQUEST (again). Held-out: 98i_evalimp1_9b (needs imp1/DONE).
# Below: 98h_imp1_9b.sh's body with IMPL=impl_imp1d and ME=98h_imp1d_9b.
# 12-16 (coordinator 09:40): the drc shards are excluded (not samples of the stage's start policy). Trainer
# impl_imp1c = impl_imp1 with configs/s_table_imp1.json from pool2's 18 episodes only (imp1c_prep/s_table.json);
# pool pool_imp1c (pool2 + restorable Flash continuations + pool_rs1 repair; sha1 in imp1c_prep/SPEC.env); start-rule
# files copied unchanged into imp1c_prep (MD5SUMS_stage_i5). The comments below still name the earlier paths.
# 98h_imp1_9b: path stage 5 = imp1, circuits after feasibility (coordinator 12-16 00:30; PATH.md "Stage 5, settled
# 12-16 00:30"; roundtable 20261215-232346-edbb P4). The rs1k trainer with one new cell and a per-cell draw:
#   code     $R9/impl_imp1 (= impl_rs1k + the improve cell, its reward and the per-cell draw; impl_imp1/MD5SUMS;
#            diff against impl_rs1k in imp1_prep/impl_imp1_vs_rs1k.diff). impl_rs1k is not touched.
#   cells    T1pub after feasibility (starts with a feasible incumbent on the training circuits), reward revised
#            12-16 01:40: H(after) - H(before), H(c, d) = [0.3 + 0.7 (41 - c) / 40] V(d), V(d) = max(0, L(d) - L(d0)) / s,
#            L = best feasible objective of one training-only local search from d (continuous edit menu, multipliers
#            fixed, at most 20 uncounted ngspice calls, common randomness by problem and d0, cached), d0 = the
#            episode's first raw-feasible design, s = the circuit's median first-feasible objective (imp1_prep/
#            s_table.json, frozen before RL: impl_imp1/configs/s_table_imp1.json); gamma 1 in this cell; -0.1 on
#            refused / malformed / unfinished rows (impl_imp1 dopt_rl/reward.py lsv1, dopt_rl/lsearch.py).
#            No hand-off (owner 12-16 05:40): episodes run to the call cap as before.
#            Repair on T1pub, T3, T4 with rs1k's reward unchanged. No T2pub cell.
#   draw     128 starts an update: T1pub after feasibility 87, T1pub repair 16, T3 repair 14, T4 repair 11; fixed and
#            learner slots half and half; window 2 counted calls (impl_imp1/configs/b1_9b.yaml, per cell).
#   harness  $R9/harness_rs1 (rs1_prep/HARNESS_RS1.md5), as rs1k
#   pool     $R9/pool_imp1b (new; pool_rs1 is not edited), sha1 in imp1_prep/SPEC.env: T1pub improve starts from the
#            lab27 step-4 training episodes behind lab27/t1c/pool2, the drc shards (gdrive:dopt_backup/imp1/
#            drc_train_episodes, complete shards only) and the stored Flash continuations (where they restore); repair
#            starts of T1pub, T3, T4 from pool_rs1. Local-search results of the pool's starts: $POOL/lsearch_seed.
#   run dir  $R9/imp1 (fresh LoRA r64 / a128, optimizer and sampler; adv_scale.json seeded from the impl's seed file);
#            Drive gdrive:dopt_backup/orchard/project/dopt_b1_9b/imp1
#   start    decided by the stage itself from files at its first start, no waiting: imp1_prep/decide_start_imp1.sh
#            (rule d in imp1_prep/start_rule_imp1.py) writes $RUN/START.env, START_RULE.json and a LOG.txt line:
#            rs1k3's stop checkpoint merged on its start (merged_t4d1pg36) into $R9/merged_rs1k3g<N> (MERGE.json,
#            SHA1SUMS), if rs1k3 ended by its progress rule, stage 98g completed, T1pub (a) of rs1k3 - its start
#            (98g's table) is not below 0, and no held-out think-budget rate of rs1k3 is above .15 in a family 98g
#            measured; otherwise $R9/merged_t4d1pg36.
# Everything else as rs1k: 4 siblings, 2 counted calls, KL .05 low_var_kl to START_MODEL, lr 1e-5, estimator c, one
# optimizer step an update, progress window 6, think line .15, T1pub stack; resumes across chain
# boundaries from the last checkpoint.
# = stage 98f_rs1k3_9b.sh with these names (up_p6/gen_p6.py). Files of the start rule and the spec:
# imp1_prep/MD5SUMS_stage_i5. Held-out: 98i_evalimp1_9b.
# Stop: the progress rule, or touch dopt_b1_9b/imp1/STOP_REQUEST.
# Exit codes as 98f; 3 also: stage 98f neither stopped nor failed, or the start rule failed; 4 also: MD5SUMS_stage_i5.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
P=$R9/rs1_prep
IMPL=$R9/impl_imp1d
HARN=$R9/harness_rs1
POOL=$R9/pool_imp1c
RUN=$R9/imp1
I5=$R9/imp1c_prep
T1C=$R9/lab27/t1c
ME=98h_imp1d_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
[ -e $CHAIN_DIR/stages/98h_imp1_9b.done ] || { log "stage 98h_imp1_9b has not ended with rc 0: nothing to resume"; exit 0; }
if [ -f $RUN/DONE ] && [ -f $RUN/STOP_REQUEST ] && [ ! -e $RUN/DONE.98h_imp1 ]; then
  mv $RUN/STOP_REQUEST $RUN/STOP_REQUEST.98h_imp1 && mv $RUN/DONE $RUN/DONE.98h_imp1 \
    || { log "ABORT: could not move 98h's STOP_REQUEST / DONE aside"; exit 3; }
  echo "$(date '+%F %T') [b1] 98h_imp1_9b ended by STOP_REQUEST for the impl change (not by the progress rule); resumed by 98h_imp1d_9b with impl_imp1d from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" >> $RUN/LOG.txt
  log "98h ended by STOP_REQUEST: DONE and STOP_REQUEST moved aside (*.98h_imp1); resuming with $IMPL"
fi
[ -f $RUN/DONE ] && { log "$RUN/DONE exists (imp1 ended by its progress rule): nothing to do"; exit 0; }
[ -e $RUN/DONE.98h_imp1 ] || { log "imp1 was not stopped by STOP_REQUEST for the impl change: nothing to resume"; exit 0; }
[ -s $RUN/START.env ] && [ -s $RUN/START_USED.sha1 ] && [ -s $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ] \
  || { log "ABORT: a resume needs $RUN/START.env, START_USED.sha1 and a checkpoint"; exit 3; }
[ -s $I5/SPEC.env ] || { log "ABORT: $I5/SPEC.env missing (the pool and families of imp1)"; exit 2; }
source $I5/SPEC.env
(cd $I5 && md5sum -c --quiet MD5SUMS_stage_i5) || { log "ABORT: $I5 fails MD5SUMS_stage_i5"; exit 4; }
[ -e $R9/rs1k3/DONE ] || [ -e $CHAIN_DIR/stages/98f_rs1k3_9b.failed ] \
  || { log "ABORT: stage 98f (rs1k3) has neither stopped ($R9/rs1k3/DONE) nor failed"; exit 3; }
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START   # a chain USR1 after this point is seen by the loops below
# first start: stage 5's start rule (CPU, this node; imp1_prep/decide_start_imp1.sh) writes $RUN/START.env
mkdir -p $RUN/logs
ST=$RUN/START.env
if [ ! -s $ST ]; then
  log "start rule: decide_start_imp1.sh (rs1k3's stop line, stage 98g's T1pub table and episodes; a checkpoint start is merged into $R9/merged_rs1k3g<N>)"
  setsid bash $I5/decide_start_imp1.sh $RUN > $RUN/logs/decide_start_${SLURM_JOB_ID:-x}.log 2>&1 &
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
unset START_MODEL START_ADAPTER START_ADAPTER_SHA1
source $ST
: "${START_MODEL:?START.env: START_MODEL unset}" "${POOL_SHA1:?SPEC.env: POOL_SHA1 unset}" "${FAMILIES:?SPEC.env: FAMILIES unset}"
STSHA=$(sha1sum < $ST | cut -c1-40)
if [ -s $RUN/START_USED.sha1 ]; then
  [ "$(cat $RUN/START_USED.sha1)" = "$STSHA" ] || { log "ABORT: $ST changed since the run's first start (sha1 $STSHA, run has $(cat $RUN/START_USED.sha1))"; exit 4; }
fi
T1PUB=${T1PUB:-1}                                   # 0: no T1pub entry in the pool, no stack
for p in "$IMPL" "$HARN" "$POOL" "$RUN" "$START_MODEL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
[ -s $IMPL/scripts/b1_stage_9b.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or fails its MD5SUMS"; exit 4; }
grep -v '^ *#' $IMPL/configs/b1_9b.yaml | grep -q 'SPEC-PENDING' \
  && { log "ABORT: $IMPL/configs/b1_9b.yaml still carries SPEC-PENDING lines"; exit 4; }
grep -q '"pending"' $IMPL/configs/adv_scale_seed_rs1.json \
  && { log "ABORT: $IMPL/configs/adv_scale_seed_rs1.json still carries the pending key"; exit 4; }
grep -q '^    use_kl_loss: true' $IMPL/configs/b1_9b.yaml && grep -q '^    kl_loss_coef: 0.05' $IMPL/configs/b1_9b.yaml \
  && grep -q '^    kl_loss_type: low_var_kl' $IMPL/configs/b1_9b.yaml && grep -q '^  save_freq: 1' $IMPL/configs/b1_9b.yaml \
  && grep -q '^    enable_sleep_mode: true' $IMPL/configs/b1_9b.yaml && grep -q '^    enforce_eager: false' $IMPL/configs/b1_9b.yaml \
  || { log "ABORT: $IMPL/configs/b1_9b.yaml lacks KL 0.05 / save_freq 1 / sleep mode / enforce_eager false"; exit 4; }
(cd $HARN && md5sum -c --quiet $P/HARNESS_RS1.md5) || { log "ABORT: $HARN fails $P/HARNESS_RS1.md5"; exit 4; }
[ -s $POOL/pool.jsonl ] && [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] \
  || { log "ABORT: $POOL/pool.jsonl missing or its sha1 is not $POOL_SHA1"; exit 4; }
if [ "$T1PUB" = 1 ]; then
  (cd $T1C && md5sum -c --quiet $P/T1PUB_STACK.md5) || { log "ABORT: the T1pub stack fails $P/T1PUB_STACK.md5"; exit 4; }
fi
# A start other than cs3 (SPEC.env START_ADAPTER + START_ADAPTER_SHA1, START_MODEL then a node-local /tmp directory):
# merged on this node when no merge of that adapter is there, as lab27's r5_merge.sh does (about 5 min per new node;
# same merge script and --expect-modules 248; the bf16 merge is deterministic, so a resumed run gets the same weights).
if [ -n "${START_ADAPTER:-}" ]; then
  ASHA=$(sha1sum < $START_ADAPTER/adapter_model.safetensors 2>/dev/null | cut -d' ' -f1)
  [ -n "$ASHA" ] && [ "$ASHA" = "${START_ADAPTER_SHA1:-}" ] || { log "ABORT: $START_ADAPTER sha1 '$ASHA' is not SPEC.env's START_ADAPTER_SHA1"; exit 4; }
  if ! { [ -s $START_MODEL/MERGE.json ] && grep -q "${ASHA:0:12}" $START_MODEL/MERGE.json; }; then
    BASE=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
    MS=$R9/rl9beval_orch/drc/rl9beval/src/merge_sft_adapter.py; CHE=$W/cache/home_r3b
    mkdir -p $RUN/logs; rm -rf $START_MODEL.tmp
    PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
    MC="env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $PYHOME $W/envs/kshot/bin/python -I $MS --base $BASE --adapter $START_ADAPTER --out $START_MODEL.tmp --expect-modules 248"
    log "merging $START_ADAPTER (sha1 ${ASHA:0:12}) into $START_MODEL"
    bash -c "$MC --dry-run && exec $MC" > $RUN/logs/merge_$(hostname -s)_${SLURM_JOB_ID:-x}.log 2>&1 \
      && [ -s $START_MODEL.tmp/MERGE.json ] && grep -q "${ASHA:0:12}" $START_MODEL.tmp/MERGE.json \
      && rm -rf $START_MODEL && mv $START_MODEL.tmp $START_MODEL \
      || { log "ABORT: merge failed ($(tail -2 $RUN/logs/merge_$(hostname -s)_${SLURM_JOB_ID:-x}.log | tr '\n' ' ' | cut -c1-300))"; exit 5; }
  fi
fi
[ -s $START_MODEL/MERGE.json ] || { log "ABORT: start weights $START_MODEL/MERGE.json missing"; exit 5; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
mkdir -p $RUN/checks
[ -s $RUN/START_USED.sha1 ] || { echo "$STSHA" > $RUN/START_USED.sha1.tmp && mv $RUN/START_USED.sha1.tmp $RUN/START_USED.sha1 && cp $ST $RUN/START_USED.env; }
# start weights: the sha1 list is checked on the first start of each chain job, in the background beside the model load
SM_BAD=$RUN/checks/start_model_${SLURM_JOB_ID:-x}.failed; rm -f $SM_BAD
if [ -s $START_MODEL.SHA1SUMS ]; then
  ( cd $START_MODEL && sha1sum -c --quiet $START_MODEL.SHA1SUMS > $RUN/checks/start_model_${SLURM_JOB_ID:-x}.log 2>&1 || touch $SM_BAD ) &
fi
# first start only: the per-cell scale of estimator c from the stage's seed file (b1_stage_9b.sh refuses to start without it)
if [ ! -f $RUN/adv_scale.json ] && [ ! -f $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ]; then
  cp $IMPL/configs/adv_scale_seed_rs1.json $RUN/adv_scale.json.tmp && mv $RUN/adv_scale.json.tmp $RUN/adv_scale.json \
    || { log "ABORT: could not seed $RUN/adv_scale.json"; exit 5; }
  log "adv_scale.json seeded from $IMPL/configs/adv_scale_seed_rs1.json"
fi
HOST=$(hostname -s); D0=$RUN/checks/d0_$HOST; HC=""
if [ ! -f $D0.ok ]; then
  T1ARG=none; [ "$T1PUB" = 1 ] && T1ARG=$T1C/stack
  setsid bash $IMPL/scripts/host_solver_check.sh $HARN $RUN/checks $T1ARG $T1C/data/train.jsonl $P/t1c_d0_ok.py ${HOST_CHECK_FILES:-} \
    > $RUN/checks/host_check_${SLURM_JOB_ID:-x}.log 2>&1 &
  HC=$!
  log "host solver lines started on $HOST (pid $HC)"
fi
log "start: run $RUN, impl $IMPL, harness $HARN, pool $POOL ($(wc -l < $POOL/pool.jsonl) prefixes), families $FAMILIES, start $START_MODEL ($(python3 -c "import json; m=json.load(open('$START_MODEL/MERGE.json')); print(m.get('adapter'), m.get('adapter_sha1','')[:12])" 2>/dev/null)), resume from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)"
export DOPT_B1_9B_MODEL=$START_MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL DOPT_B1_9B_HARNESS=$HARN
export DOPT_B1_9B_FAMILIES="$FAMILIES" DOPT_B1_9B_CONFIG_NAME=b1_9b DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE= POOL_WAIT_MIN=0 POOL_DREL=orchard/project/dopt_b1_9b/pool_imp1c
[ "$T1PUB" = 1 ] && export DOPT_B1_9B_T1PUB_STACK=$T1C/stack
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
