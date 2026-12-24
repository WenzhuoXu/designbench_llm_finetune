#!/bin/bash
# rev16 (path stage 16, 12-24; REV16_ORDER.md): the training launcher = impl_mpr1 scripts/mpr_stage_9b.sh with rev16 names:
#   trainer   python -m dopt_rl.trainer_rev16, config b1_9b_rev16, phase "rev"
#   start     $DOPT_REV16_SEED (a checkpoint directory global_step_N of stage 15 holding actor/: adapter + AdamW state): copied once, without its
#             sampler state data.pt, as this run's checkpoint N, so the first update is N + 1 on the exact head; unset: a fresh
#             adapter r64 / a128 on $DOPT_B1_9B_MODEL. progress.jsonl and the retirement table start empty either way
#   stops     as mpr1: progress_rule.py --window 24 --mode gpg_rev16 on the fixed starts, think stop (.15, two updates), STOP_REQUEST
# Exit codes: 0 stage finished ($RUN/DONE), 2 solver bundle missing, 3 harness lacks format v2, 5 inputs missing,
#             6 env / import failure, 7 trainer failed, 9 a path inside the 27B run, 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2
B=${DOPT_SOLVER_BUNDLE:-$W/dopt/solvers}
R9=$W/dopt_b1_9b
H=${DOPT_B1_9B_HARNESS:-$R9/harness_rs1}
IMPL=${DOPT_B1_9B_IMPL:?DOPT_B1_9B_IMPL unset}
RUN=${DOPT_B1_9B_RUN:?DOPT_B1_9B_RUN unset}
POOL=${DOPT_B1_9B_POOL:?DOPT_B1_9B_POOL unset}
MODEL=${DOPT_B1_9B_MODEL:?DOPT_B1_9B_MODEL unset}

for p in "$H" "$IMPL" "$RUN" "$POOL" "$MODEL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) echo "$(date '+%F %T') [rev16] ABORT: $p is inside the 27B run's $W/dopt_b1" >&2; exit 9 ;;
  esac
done
DRIVE_RUN=orchard/project/dopt_b1_9b/$(basename $RUN)
VENV=${VENV:-$W/envs/verl}
VPY=$VENV/bin/python
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
mkdir -p $RUN/logs
LOG=$RUN/LOG.txt
log() { echo "$(date '+%F %T') [rev16] $*" | tee -a $LOG; }

[ -f $RUN/DONE ] && { log "DONE exists: nothing to do"; exit 0; }
[ -f $B/env.sh ] || { log "ABORT: solver bundle $B/env.sh missing"; exit 2; }
[ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: $H lacks dopt/FORMAT_V2"; exit 3; }
[ -s $POOL/pool.jsonl ] || { log "ABORT: $POOL/pool.jsonl missing"; exit 5; }
[ -s $MODEL/MERGE.json ] || { log "ABORT: $MODEL/MERGE.json missing"; exit 5; }

$VPY -c "import transfer_queue" 2>/dev/null || { log "ABORT: $VENV lacks TransferQueue"; exit 6; }

source $B/env.sh
[ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H
export PYTHONPATH=$H:$IMPL
PYTHONNOUSERSITE=1 $DOPT_PYTHON -c "import dopt_rl.harness_worker, dopt_rl.sgo_value" 2>/dev/null \
  || { log "ABORT: $DOPT_PYTHON cannot import dopt_rl.harness_worker / sgo_value with PYTHONPATH=$PYTHONPATH"; exit 6; }
T1S=${DOPT_B1_9B_T1PUB_STACK:-}
if [ -n "$T1S" ]; then
  [ -s $T1S/agfeas/obj/sor.py ] && [ -x $T1S/ngspice_trace/ngspice.sh ] \
    || { log "ABORT: T1pub stack $T1S lacks agfeas/obj/sor.py or ngspice_trace/ngspice.sh"; exit 2; }
fi
export DOPT_B1_PYTHONPATH=$H:$IMPL DOPT_B1_RUN=$RUN DOPT_B1_POOL=$POOL DOPT_B1_CONFIGS=$IMPL/configs
export QWEN38_27B=$MODEL                                # b1 yaml's name of model.path (here the 9B start merged_fcr1g17)
unset ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES
export VERL_LOGGING_LEVEL=INFO
export PATH=$VENV/bin:$W/envs/kshot/bin:$PATH
export DOPT_B1_CPUS=${SLURM_CPUS_ON_NODE:-$(nproc)}
export DOPT_AGENT_THREADS=$(( (DOPT_B1_CPUS - 16) / 16 > 0 ? (DOPT_B1_CPUS - 16) / 16 : 1 ))
S=/tmp/wxu2_rev16_${SLURM_JOB_ID:-$$}; mkdir -p $S/slots; export DOPT_B1_SLOTS=$S/slots
if [ -n "$T1S" ]; then export DOPT_AGFEAS=$T1S/agfeas AGF_TMP=$S/agf; mkdir -p $AGF_TMP; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=$W/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TMPDIR=$S TRITON_CACHE_DIR=$S/triton TORCHINDUCTOR_CACHE_DIR=$S/inductor
export VLLM_CACHE_ROOT=$W/cache/vllm VLLM_NO_USAGE_STATS=1 XDG_CACHE_HOME=$W/cache/xdg
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
NV=/usr/local/cuda-13.0; [ -d $NV ] && export CUDA_HOME=$NV PATH=$NV/bin:$PATH
export PATH=$VENV/bin:$PATH
touch $RUN/.stage_start

log "rev16 stage on $(hostname) job ${SLURM_JOB_ID:-x}: cpus $DOPT_B1_CPUS, agent threads/worker $DOPT_AGENT_THREADS; \
gpus $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
log "pool $POOL ($(wc -l < $POOL/pool.jsonl) states), fixed $DOPT_GPK_FIXED_PKB1 + $DOPT_GPK_FIXED_27B ($(wc -l < $DOPT_GPK_FIXED_27B)); start $(basename $MODEL) + ${DOPT_REV16_SEED:-fresh LoRA r64/a128}; harness $(cat $H/COMMIT 2>/dev/null || echo ?)"
CONFIG_NAME=${DOPT_B1_9B_CONFIG_NAME:-b1_9b_rev16}
[ -s $IMPL/configs/$CONFIG_NAME.yaml ] || { log "ABORT: $IMPL/configs/$CONFIG_NAME.yaml missing"; exit 5; }
PR_WINDOW=${DOPT_B1_PR_WINDOW:-24}
PR_MODE=gpg_rev16
THINK_LINE=${DOPT_GPK_THINK_LINE:-0.15}

TP=""
stop_trainer() {
  [ -n "$TP" ] || return 0
  kill -TERM -- -$TP 2>/dev/null; sleep 30; kill -KILL -- -$TP 2>/dev/null
}
final_backup() {   # the last checkpoint on Drive whatever ended the trainer (cbd1e: global_step_19 was missed)
  local N; N=$(cat $DOPT_B1_CKPT/latest_checkpointed_iteration.txt 2>/dev/null)
  [ -n "$N" ] && [ -d $DOPT_B1_CKPT/global_step_$N/actor ] || { log "final backup: no checkpoint"; return 0; }
  if grep -qx "$N" $RUN/ckpt_backed.list 2>/dev/null; then
    echo "$(date '+%F %T') step $N already on Drive (backup loop)" >> $RUN/FINAL_BACKUP.txt; log "final backup: step $N already on Drive"; return 0
  fi
  local out; out=$(~/bin/gbk.sh $DOPT_B1_CKPT/global_step_$N $DRIVE_RUN/$(basename $DOPT_B1_CKPT)/global_step_$N keep 2>&1 | tail -3 | tr '\n' ' ')
  ~/bin/gbk.sh $RUN/progress.jsonl $DRIVE_RUN/progress.jsonl keep > /dev/null 2>&1
  ~/bin/gbk.sh $RUN/rev16_records.jsonl $DRIVE_RUN/rev16_records.jsonl keep > /dev/null 2>&1
  if echo "$out" | grep -q 'check=ok'; then
    echo "$N" >> $RUN/ckpt_backed.list; echo "$(date '+%F %T') step $N copied: $out" >> $RUN/FINAL_BACKUP.txt
    log "final backup: step $N on Drive ($DRIVE_RUN)"
  else
    echo "$(date '+%F %T') step $N NOT copied: $out" >> $RUN/FINAL_BACKUP.txt
    log "final backup: step $N not copied ($out); kept on disk"
  fi
}
cleanup() { stop_trainer; }
trap 'log "TERM/INT: stopping (resumable from the last checkpoint)"; cleanup; exit 75' TERM INT
# ── trainer ──
M=rev
export DOPT_B1_CKPT=$RUN/ckpt_$M DOPT_B1_ROLLOUT_DIR=$RUN/rollouts_$M DOPT_B1_EXP=b1_$M DOPT_B1_INIT_STATE=""
export DOPT_B1_RAY_TMP=/tmp/rb1_${SLURM_JOB_ID:-$$}_$M
mkdir -p $DOPT_B1_CKPT $DOPT_B1_ROLLOUT_DIR
if [ -n "${DOPT_REV16_SEED:-}" ] && [ ! -s $DOPT_B1_CKPT/latest_checkpointed_iteration.txt ]; then
  SN=$(basename $DOPT_REV16_SEED); SN=${SN#global_step_}
  [ -d $DOPT_REV16_SEED/actor ] && [ "$SN" -gt 0 ] 2>/dev/null || { log "ABORT: seed $DOPT_REV16_SEED is not a global_step_N with actor/"; exit 5; }
  rm -rf $DOPT_B1_CKPT/global_step_$SN.tmp; mkdir -p $DOPT_B1_CKPT/global_step_$SN.tmp
  cp -r $DOPT_REV16_SEED/actor $DOPT_B1_CKPT/global_step_$SN.tmp/ || { log "ABORT: seed copy failed"; exit 5; }
  mv $DOPT_B1_CKPT/global_step_$SN.tmp $DOPT_B1_CKPT/global_step_$SN && echo -n $SN > $DOPT_B1_CKPT/latest_checkpointed_iteration.txt
  log "seeded from $DOPT_REV16_SEED (adapter + AdamW state): first update $((SN + 1))"
fi
ck() { cat $DOPT_B1_CKPT/latest_checkpointed_iteration.txt 2>/dev/null || echo 0; }
think_stop() {   # think_budget > line on the last two updates (progress.jsonl, last record per step)
  $VPY - "$RUN/progress.jsonl" "$THINK_LINE" <<'PY'
import json, sys
last = {}
try:
    for ln in open(sys.argv[1]):
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if r.get("mode") == "gpg_rev16":
            last[int(r.get("step", 0))] = r
except OSError:
    pass
ks = sorted(last)[-2:]
line = float(sys.argv[2])
v = [last[k].get("think_budget") for k in ks]
if len(ks) == 2 and all(x is not None and float(x) > line for x in v):
    print(f"think stop: think_budget {v[0]:.3f}, {v[1]:.3f} > {line} at updates {ks[0]}, {ks[1]}")
    sys.exit(10)
sys.exit(0)
PY
}
while true; do
  extra=(trainer.total_training_steps=$(( $(ck) + 100000 )))
  log "phase $M START (resume from step $(ck)) ${extra[*]}"
  cd $RUN
  ( exec setsid $VPY -m dopt_rl.trainer_rev16 --config-path=$IMPL/configs --config-name=$CONFIG_NAME "${extra[@]}" ) \
      >> $RUN/logs/train_$M.log 2>&1 &
  TP=$!
  ( bash $IMPL/scripts/ckpt_backup_loop.sh $RUN $DOPT_B1_CKPT $TP $DRIVE_RUN >> $RUN/logs/ckpt_backup.log 2>&1 & )
  tick=0; STOPPED=""
  while kill -0 $TP 2>/dev/null; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $RUN/.stage_start ]; then
      log "chain USR1: time limit near; stopping at step $(ck)"; stop_trainer; TP=""; final_backup; exit 75
    fi
    if [ ! -e $RUN/STOP_REQUEST ]; then
      TS=$(think_stop); [ $? -eq 10 ] && { echo "$TS" > $RUN/STOP_REQUEST.tmp && mv $RUN/STOP_REQUEST.tmp $RUN/STOP_REQUEST; log "$TS"; }
    fi
    tick=$((tick + 1))
    if [ $((tick % 20)) -eq 0 ]; then
      PR_OUT=$($VPY $IMPL/scripts/progress_rule.py $RUN --window $PR_WINDOW --mode $PR_MODE 2>&1); PR_RC=$?
      [ $((tick % 120)) -eq 0 ] && log "$PR_OUT"
      [ $PR_RC -eq 10 ] && { STOPPED="progress rule: $PR_OUT"; }
    fi
    [ -e $RUN/STOP_REQUEST ] && STOPPED="STOP_REQUEST: $(tr -d '\n' < $RUN/STOP_REQUEST | cut -c1-300)"
    if [ -n "$STOPPED" ]; then
      log "STOP ($STOPPED); stopping the trainer at step $(ck) (checkpoint every update)"
      stop_trainer; TP=""; final_backup; touch $RUN/DONE
      log "rev16 finished at step $(ck): $STOPPED"; exit 0
    fi
    sleep 30
  done
  wait $TP; rc=$?
  TP=""
  rm -rf $DOPT_B1_RAY_TMP
  log "phase $M END rc=$rc at step $(ck) ($(grep -E 'step:' $RUN/logs/train_$M.log | tail -1 | cut -c1-200))"
  final_backup
  if [ $rc -ne 0 ]; then
    log "phase $M failed (tail: $(grep -v Warning $RUN/logs/train_$M.log | tail -5 | tr '\n' ' ' | cut -c1-600))"
    exit 7
  fi
  PR_OUT=$($VPY $IMPL/scripts/progress_rule.py $RUN --window $PR_WINDOW --mode $PR_MODE 2>&1); PR_RC=$?
  if [ $PR_RC -eq 10 ] || [ -e $RUN/STOP_REQUEST ]; then
    touch $RUN/DONE; log "rev16 finished: $PR_OUT $( [ -e $RUN/STOP_REQUEST ] && echo '(STOP_REQUEST)')"; exit 0
  fi
  log "trainer exited 0 at step $(ck) while the rules say continue ($PR_OUT): next start raises the ceiling"
done
