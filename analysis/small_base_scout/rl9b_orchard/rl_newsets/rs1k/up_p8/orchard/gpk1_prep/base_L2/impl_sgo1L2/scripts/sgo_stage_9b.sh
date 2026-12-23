#!/bin/bash
# sgo1 (path stage 13, 12-22): the training launcher, a copy of impl_cbd1's scripts/cbd_stage_9b.sh (itself impl_mfr1's
# b1_stage_9b.sh) with its phase logic replaced:
#   teacher   two vLLM servers of the base Qwen3.8-27B (node-local weights $DOPT_SGO_TEACHER_MODEL, tensor parallel 2 on GPUs
#             {0,1} and {2,3}, the collection's envs/verl + vLLM 0.29, served name rl9b), started before the trainer with
#             --enable-sleep-mode (VLLM_SERVER_DEV_MODE=1) and --enforce-eager, put to sleep (level 1) before the trainer
#             starts; the trainer wakes them for the teacher pass of every update (dopt_rl/teacher_worker.py) and puts
#             them back to sleep. They live until this script ends.
#   trainer   python -m dopt_rl.trainer_sgo, config $DOPT_B1_9B_CONFIG_NAME (default b1_9b_sgo1), phase "sgo";
#             trainer.total_training_steps = last checkpoint + 100000 (no fixed length: the stops below end the stage).
#   stops     (a) the owner's flat-progress rule: scripts/progress_rule.py --window 16 --mode gpg_sgo1 (first decision
#             after 48 updates; two successive window differences <= 1 Welch se); (b) the think stop: think_budget > .15
#             on two consecutive updates (progress.jsonl: the larger of the target rate over all executed turns and the
#             anchor rate) writes $RUN/STOP_REQUEST; (c) a hand-made $RUN/STOP_REQUEST. Each stops the trainer at once;
#             the run's result is the last checkpoint before the stop (amendment 9; checkpoint every update).
#   Drive     scripts/ckpt_backup_loop.sh beside the trainer (every checkpoint), and after the trainer ends, whatever the
#             reason, the last checkpoint is copied once more if the loop has not (gbk.sh, md5-checked):
#             $RUN/FINAL_BACKUP.txt records the step and the result.
# Exit codes: 0 stage finished ($RUN/DONE), 2 solver bundle missing, 3 harness lacks format v2, 5 inputs missing,
#             6 env / import failure, 7 trainer failed, 9 a path inside the 27B run, 11 teacher servers failed,
#             75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2
B=${DOPT_SOLVER_BUNDLE:-$W/dopt/solvers}
R9=$W/dopt_b1_9b
H=${DOPT_B1_9B_HARNESS:-$R9/harness_rs1}
IMPL=${DOPT_B1_9B_IMPL:?DOPT_B1_9B_IMPL unset}
RUN=${DOPT_B1_9B_RUN:?DOPT_B1_9B_RUN unset}
POOL=${DOPT_B1_9B_POOL:?DOPT_B1_9B_POOL unset}
MODEL=${DOPT_B1_9B_MODEL:?DOPT_B1_9B_MODEL unset}
TMODEL=${DOPT_SGO_TEACHER_MODEL:?DOPT_SGO_TEACHER_MODEL unset}
for p in "$H" "$IMPL" "$RUN" "$POOL" "$MODEL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) echo "$(date '+%F %T') [sgo1] ABORT: $p is inside the 27B run's $W/dopt_b1" >&2; exit 9 ;;
  esac
done
DRIVE_RUN=orchard/project/dopt_b1_9b/$(basename $RUN)
VENV=${VENV:-$W/envs/verl}
VPY=$VENV/bin/python
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
mkdir -p $RUN/logs
LOG=$RUN/LOG.txt
log() { echo "$(date '+%F %T') [sgo1] $*" | tee -a $LOG; }

[ -f $RUN/DONE ] && { log "DONE exists: nothing to do"; exit 0; }
[ -f $B/env.sh ] || { log "ABORT: solver bundle $B/env.sh missing"; exit 2; }
[ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: $H lacks dopt/FORMAT_V2"; exit 3; }
[ -s $POOL/pool.jsonl ] || { log "ABORT: $POOL/pool.jsonl missing"; exit 5; }
[ -s $MODEL/MERGE.json ] || { log "ABORT: $MODEL/MERGE.json missing"; exit 5; }
[ -e $TMODEL/.copied ] || { log "ABORT: teacher weights $TMODEL not staged"; exit 5; }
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
S=/tmp/wxu2_sgo1_${SLURM_JOB_ID:-$$}; mkdir -p $S
if [ -n "$T1S" ]; then export DOPT_AGFEAS=$T1S/agfeas AGF_TMP=$S/agf; mkdir -p $AGF_TMP; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=$W/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TMPDIR=$S TRITON_CACHE_DIR=$S/triton TORCHINDUCTOR_CACHE_DIR=$S/inductor
export VLLM_CACHE_ROOT=$W/cache/vllm VLLM_NO_USAGE_STATS=1 XDG_CACHE_HOME=$W/cache/xdg
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
NV=/usr/local/cuda-13.0; [ -d $NV ] && export CUDA_HOME=$NV PATH=$NV/bin:$PATH
export PATH=$VENV/bin:$PATH
touch $RUN/.stage_start

log "sgo1 stage on $(hostname) job ${SLURM_JOB_ID:-x}: cpus $DOPT_B1_CPUS, agent threads/worker $DOPT_AGENT_THREADS; \
gpus $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
log "pool $POOL ($(wc -l < $POOL/pool.jsonl) states); start $(basename $MODEL) + fresh LoRA r64/a128; teacher $TMODEL; harness $(cat $H/COMMIT 2>/dev/null || echo '?')"
CONFIG_NAME=${DOPT_B1_9B_CONFIG_NAME:-b1_9b_sgo1}
[ -s $IMPL/configs/$CONFIG_NAME.yaml ] || { log "ABORT: $IMPL/configs/$CONFIG_NAME.yaml missing"; exit 5; }
PR_WINDOW=${DOPT_B1_PR_WINDOW:-16}
PR_MODE=gpg_sgo1
THINK_LINE=${DOPT_SGO_THINK_LINE:-0.15}

# ── teacher servers ──
TUTIL=${DOPT_SGO_TEACHER_UTIL:-0.55}
IFS=, read -r -a G <<< "$CUDA_VISIBLE_DEVICES"
[ ${#G[@]} -ge 4 ] || { log "ABORT: need 4 GPUs, have $CUDA_VISIBLE_DEVICES"; exit 11; }
SP=(); PORTS=()
stop_teachers() { local p; for p in "${SP[@]}"; do kill -TERM -- -$p 2>/dev/null; done; sleep 20
                  for p in "${SP[@]}"; do kill -KILL -- -$p 2>/dev/null; done; SP=(); }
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
  ~/bin/gbk.sh $RUN/sgo_records.jsonl $DRIVE_RUN/sgo_records.jsonl keep > /dev/null 2>&1
  if echo "$out" | grep -q 'check=ok'; then
    echo "$N" >> $RUN/ckpt_backed.list; echo "$(date '+%F %T') step $N copied: $out" >> $RUN/FINAL_BACKUP.txt
    log "final backup: step $N on Drive ($DRIVE_RUN)"
  else
    echo "$(date '+%F %T') step $N NOT copied: $out" >> $RUN/FINAL_BACKUP.txt
    log "final backup: step $N not copied ($out); kept on disk"
  fi
}
cleanup() { stop_trainer; stop_teachers; }
trap 'log "TERM/INT: stopping (resumable from the last checkpoint)"; cleanup; exit 75' TERM INT

T0=$(date +%s)
for s in 0 1; do
  PORT=$($VPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  PORTS+=($PORT)
  ( unset PYTHONPATH LD_LIBRARY_PATH
    export VLLM_SERVER_DEV_MODE=1 CUDA_VISIBLE_DEVICES=${G[$((2*s))]},${G[$((2*s+1))]} VLLM_USE_FLASHINFER_SAMPLER=0
    exec setsid $VPY -m vllm.entrypoints.openai.api_server --model $TMODEL \
      --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
      --tensor-parallel-size 2 --gpu-memory-utilization $TUTIL --max-num-seqs 8 --max-num-batched-tokens 8192 \
      --enable-sleep-mode --enforce-eager --max-logprobs 20 \
      --limit-mm-per-prompt '{"image":0,"video":0}' ) > $RUN/logs/teacher_$s.${SLURM_JOB_ID:-x}.log 2>&1 &
  SP+=($!)
done
for s in 0 1; do
  U=http://127.0.0.1:${PORTS[$s]}
  until curl -sf "$U/v1/models" 2>/dev/null | grep -q '"rl9b"'; do
    kill -0 ${SP[$s]} 2>/dev/null || { log "ABORT: teacher $s exited ($(grep -iE 'error' $RUN/logs/teacher_$s.${SLURM_JOB_ID:-x}.log | tail -2 | cut -c1-300))"; cleanup; exit 11; }
    [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT: teacher $s not ready in 60 min"; cleanup; exit 11; }
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $RUN/.stage_start ]; then log "chain USR1 during teacher start"; cleanup; exit 75; fi
    sleep 10
  done
  curl -sf -X POST "$U/sleep?level=1" > /dev/null || { log "ABORT: teacher $s refused /sleep"; cleanup; exit 11; }
  for i in $(seq 1 60); do curl -sf "$U/is_sleeping" | grep -q true && break; sleep 5; done
  curl -sf "$U/is_sleeping" | grep -q true || { log "ABORT: teacher $s did not sleep"; cleanup; exit 11; }
  log "teacher $s ready and asleep ($(( $(date +%s) - T0 )) s) on $U; $(grep -hE 'GPU KV cache size' $RUN/logs/teacher_$s.${SLURM_JOB_ID:-x}.log | tail -1 | cut -c1-160)"
done
export DOPT_SGO_TEACHER_URLS=http://127.0.0.1:${PORTS[0]},http://127.0.0.1:${PORTS[1]}
log "teachers asleep: gpus $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ' ')"

# ── trainer ──
M=sgo
export DOPT_B1_CKPT=$RUN/ckpt_$M DOPT_B1_ROLLOUT_DIR=$RUN/rollouts_$M DOPT_B1_EXP=b1_$M DOPT_B1_INIT_STATE=""
export DOPT_B1_RAY_TMP=/tmp/rb1_${SLURM_JOB_ID:-$$}_$M
mkdir -p $DOPT_B1_CKPT $DOPT_B1_ROLLOUT_DIR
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
        if r.get("mode") == "gpg_sgo1":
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
  ( exec setsid $VPY -m dopt_rl.trainer_sgo --config-path=$IMPL/configs --config-name=$CONFIG_NAME "${extra[@]}" ) \
      >> $RUN/logs/train_$M.log 2>&1 &
  TP=$!
  ( bash $IMPL/scripts/ckpt_backup_loop.sh $RUN $DOPT_B1_CKPT $TP $DRIVE_RUN >> $RUN/logs/ckpt_backup.log 2>&1 & )
  tick=0; STOPPED=""
  while kill -0 $TP 2>/dev/null; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $RUN/.stage_start ]; then
      log "chain USR1: time limit near; stopping at step $(ck)"; stop_trainer; TP=""; final_backup; stop_teachers; exit 75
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
      stop_trainer; TP=""; final_backup; stop_teachers; touch $RUN/DONE
      log "sgo1 finished at step $(ck): $STOPPED"; exit 0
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
    stop_teachers; exit 7
  fi
  PR_OUT=$($VPY $IMPL/scripts/progress_rule.py $RUN --window $PR_WINDOW --mode $PR_MODE 2>&1); PR_RC=$?
  if [ $PR_RC -eq 10 ] || [ -e $RUN/STOP_REQUEST ]; then
    stop_teachers; touch $RUN/DONE; log "sgo1 finished: $PR_OUT $( [ -e $RUN/STOP_REQUEST ] && echo '(STOP_REQUEST)')"; exit 0
  fi
  log "trainer exited 0 at step $(ck) while the rules say continue ($PR_OUT): next start raises the ceiling"
done
