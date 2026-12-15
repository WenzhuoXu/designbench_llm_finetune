#!/bin/bash
# 98a_rs1k2_9b = stage 98 (rs1k, header below) run again from a start that is decided after the install (coordinator
# 12-14 23:30: which checkpoint each stage starts from is settled first). Differences from 98, nothing else:
#   start    ONE file, $P/START_rs1k2.env, written last (temp name + mv). The stage waits for it as stage 87 waited
#            for START.env (stage 87's seven lines: GPUs idle until the file is there, exit 75 at a chain USR1).
#            Contents as START_rs1k.env: START_MODEL = a stored merged directory with MERGE.json (its
#            <dir>.SHA1SUMS checked when present), or START_ADAPTER + START_ADAPTER_SHA1 with a node-local
#            START_MODEL (an adapter on the Qwen3.5-9B snapshot, merged on the node); START_NAME, REF_NAME and
#            START_REF_<F> for stage 98b. The fresh LoRA sits on START_MODEL, so the KL 0.05 reference pass is the
#            start. Prepared candidate: $P/START_rs1k2.env.t4d1c38 (t4d1c step 38 merged on cs3 =
#            $R9/merged_t4d1c38, adapter sha1 2df093e33c65, merged_t4d1c38.SHA1SUMS).
#   run dir  $R9/rs1k2 (fresh LoRA, optimizer and sampler; adv_scale.json seeded from the same seed file); Drive
#            gdrive:dopt_backup/orchard/project/dopt_b1_9b/rs1k2
# Same code tree impl_rs1k, pool_rs1, harness_rs1, T1pub stack, SPEC.env, draw (T1pub 103 / T3 14 / T4 11), 2-call
# window, estimator c, lr 1e-5, LoRA r64 / a128, KL 0.05 low_var_kl, progress rule (window 6), STOP_REQUEST stop,
# checkpoint every update with its Drive backup. Held-out: 98b_evalrs1k2_9b.
# Stop: the progress rule, or touch dopt_b1_9b/rs1k2/STOP_REQUEST.
# 98_rs1k_9b = stage 87 (rs1, header below) run again in full with a KL term of 0.05 to its start model cs3 (decision
# 12-14: rs1 was stopped at update 8, think-budget share .038 -> .195 with KL 0). Differences from 87, nothing else:
#   code     $R9/impl_rs1k = impl_rs1 byte for byte except configs/b1_9b.yaml (use_kl_loss true, kl_loss_coef 0.05,
#            kl_loss_type low_var_kl) and dopt_rl/trainer.py (impl_t4d1's _compute_ref_log_prob override added: one
#            adapter-on forward before the first KL reference pass of a trainer process); MD5SUMS checked
#   run dir  $R9/rs1k (fresh LoRA, fresh optimizer and sampler, adv_scale.json seeded from the same seed file)
#   start    $P/START_rs1k.env, written at install = the file rs1 started from (cs3 = merged_run3 and the three stored
#            held-out reference folders); the stage does not wait for a start decision
# Same pool_rs1, harness_rs1, T1pub stack, SPEC.env, draw (T1pub 103 / T3 14 / T4 11), 2-call window, estimator c,
# lr 1e-5, LoRA r64 / a128, progress rule (window 6), STOP_REQUEST stop, checkpoint every update with its Drive backup
# (gdrive:dopt_backup/orchard/project/dopt_b1_9b/rs1k). Held-out: 99_evalrs1k_9b.
# Stop: the progress rule, or touch dopt_b1_9b/rs1k/STOP_REQUEST.
# Chain stage (dopt_sft/chain_v3.sh): 9B RL rs1 = RL stage 1 ("reach feasibility", PLAN_capstage_20261208.md stage 1) on
# the new problem sets, by the coordinator's specification of 12-13: repair (infeasible-incumbent) starts only, from
# T1pub (AnalogGym amplifiers as published, 9 train circuits), T4 v4.2 (ThermalEnvR2, rev2 solver) and T3; no T2pub.
# Machinery = cap1's (60_cap1_9b.sh; veRL 4f8f090a in envs/verl): 128 start states x 4 own siblings per update, 2-call
# window, repair windows end at the first feasible design, reward.py unchanged (half the reduction of held violation,
# first feasibility half the remaining violation + .5, -.1 for a refused / malformed / unfinished decision), estimator
# c, dopt_gpg, KL 0, fresh LoRA r64 / alpha 128 on the start weights, lr 1e-5, one optimizer step per update,
# bypass_mode true, four TP1 vLLM replicas with sleep mode (every GPU generates, then every GPU trains), checkpoint
# every update (save_freq 1, each backed up to gdrive:dopt_backup/orchard/project/dopt_b1_9b/rs1), resume_mode auto
# (LoRA + Adam + sampler state in data.pt, the per-cell scale in adv_scale.json, a finished rollout in rollout_cache).
# Length: no fixed number of updates. The standing flat-progress rule ends the stage (scripts/progress_rule.py, window
# 6: first decision after 18 updates, stop when two successive window differences are <= 1 Welch se); then DONE.
#   code      $R9/impl_rs1 = impl_cap1 with pool.py (dopt_families), harness_worker.py (s_P null on repair entries),
#             trainer.py (a cell absent from the seed is divided by its own range), scripts/b1_stage_9b.sh (stop rule),
#             configs/b1_9b.yaml and configs/adv_scale_seed_rs1.json changed; MD5SUMS checked
#   harness   $R9/harness_rs1 = a copy of lab27/t1c/harness_t1c (dopt 55159df + t4_thermal_r2 + t2pub_airfoil +
#             t1pub_analog; registry T4_thermal -> ThermalEnvR2, T2pub, T1pub), HARNESS_RS1.md5 checked; the lab27
#             stages' own harness directories are only read at install
#   pool      $R9/pool_rs1 (scripts/make_pool_rs1.py at install; sha1 in SPEC.env): train problems, repair entries only
#   T1pub     solver stack lab27/t1c/stack (read only; T1PUB_STACK.md5 checked)
#   start     ONE variable, rs1_prep/START.env (written when the coordinator's decision on stage 86's T1pub table is
#             in; the stage waits for the file, GPUs idle, and exits 75 at a chain USR1). START_MODEL: a merged model
#             directory with MERGE.json (cs3 = $R9/merged_run3, its <dir>.SHA1SUMS checked). The step-6 adapter instead:
#             START_ADAPTER + START_ADAPTER_SHA1 and a node-local START_MODEL under /tmp, merged by this stage on each
#             new node as lab27's r5_merge.sh does (~5 min). The file's sha1 is kept in rs1/START_USED.sha1 at the first
#             start; a later start with a different file is refused (exit 4): the checkpoints belong to one start.
#   run dir   $R9/rs1; adv_scale.json seeded on the first start from impl_rs1/configs/adv_scale_seed_rs1.json
#             (T3|repair, T4|repair; T1pub|repair takes its own range of the first update)
# Boundary: chain USR1 (10 min before the job's limit) -> the trainer is stopped with dopt_sft/code/usr1_boundary.sh
# (every process of the tree, GPUs free) and the stage exits 75; the successor chain job reruns it and veRL resumes from
# the last checkpoint (at most the running update is redone; its rollout is reused when it was already cached).
# Per-host solver lines (scripts/host_solver_check.sh, the collection chains' own) run in the background on a host
# without rs1/checks/d0_<host>.ok; a failure stops the trainer before update 1 is saved (exit 2).
# After update 1 the phase times are written beside cap1's to rs1/phase_times_u1.txt (scripts/phase_times.py).
# Stop: the progress rule, or touch $R9/rs1/STOP_REQUEST (b1_stage_9b.sh: trainer stopped, DONE written, exit 0).
# Exit codes: b1_stage_9b.sh's (0 finished, 5 pool / merged weights / seed missing, 6 registry or veRL env, 7 trainer
# failed, 9 a path inside dopt_b1, 75 time limit); 2 SPEC.env / usr1_boundary.sh missing, or the host solver lines
# failed; 3 GPUs not free after 10 min; 4 impl / harness / stack md5, SPEC-PENDING left, pool or start-model sha1.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
P=$R9/rs1_prep
IMPL=$R9/impl_rs1k
HARN=$R9/harness_rs1
POOL=$R9/pool_rs1
RUN=$R9/rs1k2
T1C=$R9/lab27/t1c
ME=98a_rs1k2_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
[ -f $RUN/DONE ] && { log "$RUN/DONE exists: nothing to do"; exit 0; }
[ -s $P/SPEC.env ] || { log "ABORT: $P/SPEC.env missing (written at install from the coordinator's specification)"; exit 2; }
source $P/SPEC.env
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START   # a chain USR1 after this point is seen by the loops below
ST=$P/START_rs1k2.env
if [ ! -s $ST ]; then
  log "waiting for $ST (the start-model decision); GPUs idle until it is written"
  while [ ! -s $ST ]; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then log "chain USR1 while waiting for $ST"; rm -f $START; exit 75; fi
    sleep 20
  done
fi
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
export DOPT_B1_9B_FAMILIES="$FAMILIES" DOPT_B1_9B_CONFIG_NAME=b1_9b DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE= POOL_WAIT_MIN=0 POOL_DREL=orchard/project/dopt_b1_9b/pool_rs1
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
