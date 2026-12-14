#!/bin/bash
# rs1 (RL stage 1 on the new problem sets, 12-13): impl_cap1's copy (md5 78b6d004) with five changes:
#   T1pub solver stack   DOPT_B1_9B_T1PUB_STACK (the stack directory of the T1pub collection: agfeas/, ngspice_trace/) is
#                        exported to the harness workers as DOPT_AGFEAS = <stack>/agfeas (dopt/families/t1pub_analog/env.py)
#                        and AGF_TMP = this job's /tmp directory (agfeas_eval.py makes one mkdtemp per call there);
#                        b1_9b.yaml passes both through ray's runtime_env. Unset = no T1pub in the pool.
#   registry             the bundle python must find every family id of DOPT_B1_9B_FAMILIES in the harness registry
#                        (harness_rs1: T1pub, T2pub, T4 -> ThermalEnvR2), else exit 6
#   scale seed           the 27B seed block is gone: on a first start without $RUN/adv_scale.json the script exits 5
#                        (stages/87_rs1_9b.sh seeds it from the stage's own seed file, as 60_cap1_9b.sh did)
#   config name          --config-name=$DOPT_B1_9B_CONFIG_NAME (default b1_9b)
#   stop rule            the standing flat-progress rule as the stages since cap4 run it (impl_cap5fv's lines):
#                        scripts/progress_rule.py --window $DOPT_B1_PR_WINDOW (default 6) --mode $DOPT_B1_PR_MODE: three
#                        adjacent windows of 6 updates, stop when both successive differences are <= 1 Welch se, so the
#                        first decision is after 18 updates. DONE is written ONLY on a rule stop or $RUN/STOP_REQUEST;
#                        every phase start passes trainer.total_training_steps = last checkpoint + 100000 (constant lr:
#                        the ceiling changes nothing else), and a trainer exit at the ceiling restarts the phase.
# Everything else (phases, USR1 -> rc 75, checkpoint backup, exit codes) is impl_cap1's.
# 9B line (prepared 2026-12-05, not run): scripts/b1_stage.sh (md5 ba4c7e6e) for Qwen3.5-9B on the same 4 H100 node.
# Changes: defaults under $W/dopt_b1_9b (impl, run1, pool_v1_9b, harness = commit 55159df's dopt, merged SFT model),
# POOL_DREL trace/scratch/dopt/b1/pool_v1_9b, --config-name=b1_9b, the start = merged SFT dir + fresh LoRA (MERGE.json
# checked), log text. Phases, resume, progress rule and exit codes are those of b1_stage.sh.
# 12-05 evening (coordinator's review): 9B paths only from DOPT_B1_9B_* (never the 27B's DOPT_B1_RUN / DOPT_B1_POOL /
# QWEN38_27B) and refused inside $W/dopt_b1; adv_scale.json seeded from the 27B's S on the first start; the checkpoint
# backup loop of 40_b1.sh (the 27B's live stage = b1_stage.sh + that one line) started beside the trainer, writing to
# gdrive:dopt_backup/orchard/project/dopt_b1_9b/<run>.
# Original header:
# Orchard chain stage: B1 learner RL (analysis/dopt_b1/design_v2.md) on one node, 4 H100, veRL 4f8f090a
# in /project/community/wxu2/envs/verl. Installed like dopt_sft/pending/20_sft.sh: copy to
# <chain dir>/stages/<NN>_b1.sh by temp name + mv; chain.sh runs it with bash and marks .done on exit 0.
#
# Phases (one prespecified conditional method, section 9):
#   gpg   GPG from the base with a fresh LoRA (lr 1e-5; v3 2026-12-03, no cold start). After update 1 the trainer computes
#         rate = 1,440 x contrast groups / update minutes and writes $RUN/trigger.json:
#           mode gpg  -> GPG continues in the same process to trainer.total_training_steps;
#           mode pair -> update 1's GPG step is not saved, the process ends, and this stage starts:
#   pair  the P7 fallback: a fresh run from a re-initialised LoRA on the base (fresh optimiser, lr 1.2e-4),
#         reference = the stock adapter-off pass (the base), round 1 on update 1's kept branch rows, then
#         four siblings per prefix per round, one optimizer step per 64 pairs.
# Resume: veRL resume_mode=auto from $RUN/ckpt_<phase> (LoRA + Adam state, data.pt with the sampler);
#         trigger.json decides the phase. Re-running this script continues where it stopped.
# Exit codes: 0 run finished ($RUN/DONE), 2 solver bundle missing, 3 harness lacks format v2,
#             5 pool missing, 6 veRL env lacks TransferQueue (run
#             scripts/install_deps.sh on the login node) or the bundle python cannot import the harness
#             worker, 7 trainer failed, 8 GPG phase ended at
#             the trigger step without trigger.json, 75 stopped at the chain's time limit (resumable).
#             9B (12-05 evening): 9 a 9B path resolves into the 27B run's $W/dopt_b1.
set -uo pipefail
W=/project/community/wxu2
B=${DOPT_SOLVER_BUNDLE:-$W/dopt/solvers}
R9=$W/dopt_b1_9b
# 12-05 evening: the 9B paths are never taken from the 27B's variables. The 27B stage exports DOPT_B1_RUN, DOPT_B1_POOL
# and QWEN38_27B (40_b1.sh), and a shell or chain that ran it can still carry them; inheriting them would train the 9B
# in the 27B's run dir or on its pool. Overrides use the 9B names below; the 27B names are exported further down, set
# from these, for b1_9b.yaml.
H=${DOPT_B1_9B_HARNESS:-$R9/harness}                  # dopt at commit 55159df = drc repo_meas (the 9B episodes' harness)
IMPL=${DOPT_B1_9B_IMPL:-$R9/impl}                     # Orchard dopt_b1/impl copy + the 9B overlay (deploy_9b.sh)
RUN=${DOPT_B1_9B_RUN:-$R9/run1}
POOL=${DOPT_B1_9B_POOL:-$R9/pool_v1_9b}               # pool.jsonl + episodes/ from build_pool_9b_trace.sh
MODEL=${DOPT_B1_9B_MODEL:-$R9/merged_run3}            # merged SFT start (scripts/merge_sft_adapter.py)
for p in "$H" "$IMPL" "$RUN" "$POOL" "$MODEL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) echo "$(date '+%F %T') [b1] ABORT: $p is inside the 27B run's $W/dopt_b1" >&2; exit 9 ;;
  esac
done
DRIVE_RUN=orchard/project/dopt_b1_9b/$(basename $RUN)  # Drive folder of this run's checkpoints (ckpt_backup_loop.sh)
VENV=${VENV:-$W/envs/verl}
VPY=$VENV/bin/python
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}                     # chain.sh touches $CHAIN_DIR/USR1 10 min before its time limit
mkdir -p $RUN/logs
LOG=$RUN/LOG.txt
log() { echo "$(date '+%F %T') [b1] $*" | tee -a $LOG; }

[ -f $RUN/DONE ] && { log "DONE exists: nothing to do"; exit 0; }
[ -f $B/env.sh ] || { log "ABORT: solver bundle $B/env.sh missing"; exit 2; }
[ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: $H lacks dopt/FORMAT_V2"; exit 3; }
# v3: the pool is built on trace after the base-on-train episodes land (scripts/build_pool.sh) and relayed by
# Drive; fetch it here, waiting up to POOL_WAIT_MIN (default 180) minutes before giving up.
RC=${RCLONE:-rclone}; POOL_DREL=${POOL_DREL:-trace/scratch/dopt/b1/pool_v1_9b}; POOL_WAIT_MIN=${POOL_WAIT_MIN:-180}
waited=0
while [ ! -s $POOL/pool.jsonl ]; do
  if $RC lsf gdrive:dopt_backup/$POOL_DREL/pool.jsonl --contimeout 30s --timeout 120s >/dev/null 2>&1; then
    log "fetching pool from gdrive:dopt_backup/$POOL_DREL"
    mkdir -p $POOL.tmp && $RC copy gdrive:dopt_backup/$POOL_DREL $POOL.tmp -l --contimeout 30s --timeout 300s >> $RUN/logs/pool_fetch.log 2>&1       && [ -s $POOL.tmp/pool.jsonl ] && rm -rf $POOL && mv $POOL.tmp $POOL && break
  fi
  [ $waited -ge $POOL_WAIT_MIN ] && { log "ABORT: pool $POOL/pool.jsonl missing after ${waited} min"; exit 5; }
  sleep 300; waited=$((waited + 5))
done
[ -s $MODEL/MERGE.json ] || { log "ABORT: $MODEL/MERGE.json missing (merged SFT start, scripts/merge_sft_adapter.py)"; exit 5; }
$VPY -c "import transfer_queue" 2>/dev/null || { log "ABORT: $VENV lacks TransferQueue (scripts/install_deps.sh)"; exit 6; }

source $B/env.sh                                       # solver paths (DOPT_NGSPICE, DOPT_XFOIL, DOPT_PDK, ...) and
                                                       # DOPT_PYTHON, the bundle python the harness workers run under
# 9B: pinned numerics (bundle env_pinned.sh: python_pinned, numpy X86_V3, OpenBLAS Zen, glibc 2.28 libm), identical to
# trace, where the pool is built and replay-verified; prefix restores in the harness workers then match bitwise
[ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H
export PYTHONPATH=$H:$IMPL
# the harness side of every session (render, solves, reward) runs in dopt_rl/harness_worker.py under the bundle python
PYTHONNOUSERSITE=1 $DOPT_PYTHON -c "import dopt_rl.harness_worker" 2>/dev/null \
  || { log "ABORT: $DOPT_PYTHON cannot import dopt_rl.harness_worker with PYTHONPATH=$PYTHONPATH"; exit 6; }
# rs1: every family id of the pool is in the harness registry (T1pub / T2pub registered, T4 = ThermalEnvR2)
FAMS=${DOPT_B1_9B_FAMILIES:-}
if [ -n "$FAMS" ]; then
  REG=$(PYTHONNOUSERSITE=1 $DOPT_PYTHON -c "
import sys
from dopt.families import FAMILIES, TRAINED
miss = [f for f in sys.argv[1].replace(',', ' ').split() if f not in FAMILIES]
print('missing', miss, '| T4_thermal ->', TRAINED['T4_thermal'][1])
sys.exit(1 if miss else 0)" "$FAMS" 2>&1) || { log "ABORT: harness $H registry: $REG"; exit 6; }
  log "harness registry holds $FAMS ($REG)"
fi
# rs1: T1pub solver stack (unset = no T1pub entry in the pool)
T1S=${DOPT_B1_9B_T1PUB_STACK:-}
if [ -n "$T1S" ]; then
  [ -s $T1S/agfeas/obj/sor.py ] && [ -x $T1S/ngspice_trace/ngspice.sh ] \
    || { log "ABORT: T1pub stack $T1S lacks agfeas/obj/sor.py or ngspice_trace/ngspice.sh"; exit 2; }
fi
export DOPT_B1_PYTHONPATH=$H:$IMPL DOPT_B1_RUN=$RUN DOPT_B1_POOL=$POOL DOPT_B1_CONFIGS=$IMPL/configs
export QWEN38_27B=$MODEL
# Orchard's Slurm sets ROCR_VISIBLE_DEVICES and GPU_DEVICE_ORDINAL beside CUDA_VISIBLE_DEVICES; veRL's worker
# (single_controller/base/worker.py:267) refuses ROCR with CUDA set, so the AMD-only variables are dropped here.
unset ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES
export VERL_LOGGING_LEVEL=INFO   # prints veRL's GPU-memory lines around the weight sync (engine_workers.py update_weights)
# FlashInfer JIT-compiles kernels with ninja; ninja lives in the base env's bin (as stage 10: PATH=$(dirname $VPY))
export PATH=$VENV/bin:$W/envs/kshot/bin:$PATH
export DOPT_B1_CPUS=${SLURM_CPUS_ON_NODE:-$(nproc)}
# 16 = agent.num_workers: harness worker processes per agent-loop worker (dopt_rl/harness_worker.py, one op at a
# time each), so all agent-loop workers together run at most the allocation's CPUs of solver processes
export DOPT_AGENT_THREADS=$(( (DOPT_B1_CPUS - 16) / 16 > 0 ? (DOPT_B1_CPUS - 16) / 16 : 1 ))
S=/tmp/wxu2_b1_${SLURM_JOB_ID:-$$}; mkdir -p $S
if [ -n "$T1S" ]; then export DOPT_AGFEAS=$T1S/agfeas AGF_TMP=$S/agf; mkdir -p $AGF_TMP; fi   # rs1: T1pub decks on the node
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=$W/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TMPDIR=$S TRITON_CACHE_DIR=$S/triton TORCHINDUCTOR_CACHE_DIR=$S/inductor
export VLLM_CACHE_ROOT=$W/cache/vllm VLLM_NO_USAGE_STATS=1 XDG_CACHE_HOME=$W/cache/xdg
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
NV=/usr/local/cuda-13.0; [ -d $NV ] && export CUDA_HOME=$NV PATH=$NV/bin:$PATH
export PATH=$VENV/bin:$PATH                             # ninja for the vLLM engine build (as the base stage)
touch $RUN/.stage_start

log "B1 stage on $(hostname) job ${SLURM_JOB_ID:-x}: cpus $DOPT_B1_CPUS, agent threads/worker $DOPT_AGENT_THREADS; \
gpus $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
log "pool $POOL ($(wc -l < $POOL/pool.jsonl) prefixes, sha1 $(cut -c1-12 $POOL/pool.sha1 2>/dev/null || echo '?')); \
start = merged SFT $(basename $MODEL) ($($VPY -c "import json; m=json.load(open('$MODEL/MERGE.json')); print(m['adapter'], m['adapter_sha1'][:12])" 2>/dev/null)) + fresh LoRA r64/a128; harness $(cat $H/COMMIT 2>/dev/null || echo '?')"

# 12-05 evening: estimator c's per-cell scale (adv.py AdvScale) starts from S = {} in a new run dir, and with S = {}
# update 1 has neither the per-cell scale-down nor the clip (scale_divisors / scale_ref return {} / None), the state
# the 12-04 audit replaced. On the first start (no adv_scale.json, no checkpoint) S is seeded with the 27B run's
# current S (dopt_b1/run1/adv_scale.json, read only), steps [], beta 0.2, gain 2.1; the EMA (beta 0.2) then moves S
# to the 9B's own ranges. If the 27B file cannot be read, the copy impl/configs/adv_scale_seed_27b.json is used.
# rs1: the 27B seed is never used here. stages/87_rs1_9b.sh writes $RUN/adv_scale.json from the stage's seed file
# before the first start; without it update 1 would run with S = {}.
if [ ! -f $RUN/adv_scale.json ] && [ ! -f $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ]; then
  log "ABORT: first start without $RUN/adv_scale.json (the stage seeds it)"; exit 5
fi
log "adv_scale.json: $($VPY -c "import json; s=json.load(open('$RUN/adv_scale.json')); print(' '.join('%s=%.4g' % kv for kv in sorted(s['S'].items())), '| gain', s.get('gain'), '| steps', len(s.get('steps', [])))" 2>/dev/null)"
CONFIG_NAME=${DOPT_B1_9B_CONFIG_NAME:-b1_9b}
PR_WINDOW=${DOPT_B1_PR_WINDOW:-6}                          # progress-rule window (stages since cap4)
PR_MODE=${DOPT_B1_PR_MODE:-}                               # count only this tag; empty = the last record's tag
[ -s $IMPL/configs/$CONFIG_NAME.yaml ] || { log "ABORT: $IMPL/configs/$CONFIG_NAME.yaml missing"; exit 5; }


trigger_mode() { $VPY -c "import json; print(json.load(open('$RUN/trigger.json')).get('mode', ''))" 2>/dev/null; }

TP=""
stop_trainer() {
  [ -n "$TP" ] || return 0
  kill -TERM -- -$TP 2>/dev/null; sleep 30; kill -KILL -- -$TP 2>/dev/null
}
trap 'log "TERM/INT: stopping the trainer (resumable from the last checkpoint)"; stop_trainer; exit 75' TERM INT

run_phase() {   # $1 = gpg | pair; returns 0 when the trainer exits 0
  local M=$1
  local extra=()
  export DOPT_B1_CKPT=$RUN/ckpt_$M DOPT_B1_ROLLOUT_DIR=$RUN/rollouts_$M DOPT_B1_EXP=b1_$M
  export DOPT_B1_RAY_TMP=/tmp/rb1_${SLURM_JOB_ID:-$$}_$M  # short: Ray's unix socket paths are length-limited
  if [ "$M" = pair ]; then
    export DOPT_B1_INIT_STATE=$RUN/fallback/sampler_after_update1.pt
    [ -f $RUN/fallback/update1_branch_rows.pt ] || { log "ABORT: pair mode inputs missing in $RUN/fallback"; return 7; }
    # the sampler state is optional (pool.py:295-297): without it the sampler starts from the pool as built
    [ -f $DOPT_B1_INIT_STATE ] || log "no sampler_after_update1.pt: pair mode starts with a fresh sampler"
    # v3 (Gemini v3 review): pair mode copies pref1's exact LoRA geometry and optimiser, so its per-step dynamics
    # match the one record of this loss: alpha 128 / r 64, lr 3e-5, 7 warm-up steps (pref1: 3% of 216), then constant.
    extra=(dopt.mode=pair actor_rollout_ref.model.lora_alpha=128 actor_rollout_ref.actor.optim.lr=3e-5 actor_rollout_ref.actor.optim.lr_warmup_steps=7)
  else
    export DOPT_B1_INIT_STATE=""
    # the step ceiling is always 100000 updates past the current checkpoint (constant lr, so the ceiling changes
    # nothing else); a trainer exit at the ceiling is followed by another phase start, never by DONE
    extra=(trainer.total_training_steps=$(( $(cat $DOPT_B1_CKPT/latest_checkpointed_iteration.txt 2>/dev/null || echo 0) + 100000 )))
  fi
  mkdir -p $DOPT_B1_CKPT $DOPT_B1_ROLLOUT_DIR
  log "phase $M START (resume from step $(cat $DOPT_B1_CKPT/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)) ${extra[*]}"
  cd $RUN
  ( exec setsid $VPY -m dopt_rl.trainer --config-path=$IMPL/configs --config-name=$CONFIG_NAME "${extra[@]}" ) \
      >> $RUN/logs/train_$M.log 2>&1 &
  TP=$!
  # 12-05 evening: every checkpoint and progress.jsonl to Drive, as 40_b1.sh does for the 27B, but into this run's own
  # folder (gdrive:dopt_backup/$DRIVE_RUN); the loop ends with the trainer
  ( bash $IMPL/scripts/ckpt_backup_loop.sh $RUN $DOPT_B1_CKPT $TP $DRIVE_RUN >> $RUN/logs/ckpt_backup.log 2>&1 & )
  local tick=0
  while kill -0 $TP 2>/dev/null; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $RUN/.stage_start ]; then
      log "chain USR1: time limit near; stopping phase $M at step $(cat $DOPT_B1_CKPT/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)"
      stop_trainer; exit 75
    fi
    tick=$((tick + 1))
    if [ $((tick % 20)) -eq 0 ]; then            # every 10 min: the owner's progress rule (scripts/progress_rule.py)
      PR_OUT=$($VPY $IMPL/scripts/progress_rule.py $RUN --window $PR_WINDOW --mode "$PR_MODE" 2>&1); PR_RC=$?
      [ $((tick % 120)) -eq 0 ] && log "$PR_OUT"
      if [ $PR_RC -eq 10 ] || [ -e $RUN/STOP_REQUEST ]; then
        log "STOP: $PR_OUT $( [ -e $RUN/STOP_REQUEST ] && echo '(STOP_REQUEST file)'); stopping phase $M at step $(cat $DOPT_B1_CKPT/latest_checkpointed_iteration.txt 2>/dev/null || echo 0) (checkpoint every update)"
        stop_trainer; touch $RUN/DONE; log "B1 finished by the progress rule"; exit 0
      fi
    fi
    sleep 30
  done
  wait $TP; local rc=$?
  TP=""
  rm -rf $DOPT_B1_RAY_TMP
  log "phase $M END rc=$rc at step $(cat $DOPT_B1_CKPT/latest_checkpointed_iteration.txt 2>/dev/null || echo 0) \
($(grep -E 'step:|dopt/contrast' $RUN/logs/train_$M.log | tail -1 | cut -c1-200))"
  [ $rc -eq 0 ] || { log "phase $M failed (tail: $(tail -5 $RUN/logs/train_$M.log | tr '\n' ' ' | cut -c1-400))"; return 7; }
  return 0
}

MODE=$(trigger_mode)
if [ "$MODE" != pair ]; then
  while true; do
    run_phase gpg || exit $?
    MODE=$(trigger_mode)
    [ -n "$MODE" ] || { log "ABORT: the GPG phase ended without $RUN/trigger.json"; exit 8; }
    [ "$MODE" = gpg ] || break
    # a normal trainer exit is not the end of the stage; only the progress rule or STOP_REQUEST writes DONE
    PR_OUT=$($VPY $IMPL/scripts/progress_rule.py $RUN --window $PR_WINDOW --mode "$PR_MODE" 2>&1); PR_RC=$?
    if [ $PR_RC -eq 10 ] || [ -e $RUN/STOP_REQUEST ]; then
      touch $RUN/DONE; log "B1 finished (GPG): $PR_OUT $( [ -e $RUN/STOP_REQUEST ] && echo '(STOP_REQUEST file)')"; exit 0
    fi
    log "trainer exited at step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0) while the rule says continue ($PR_OUT); next phase start raises the ceiling"
  done
  log "trigger: $(cat $RUN/trigger.json | tr -d '\n' | cut -c1-400)"
fi
run_phase pair || exit $?
touch $RUN/DONE
log "B1 finished (pair form after the trigger)"
exit 0
