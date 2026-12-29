#!/bin/bash
# eval_tr.sh (review of 12-29, Task 8.2; serving and client of d1u_ek/eval_d1.sh): the 9 T1pub TRAINING circuits x seeds 0-2 as whole 40-call episodes, for
# diag1_unpin_rl at its last checkpoint and for its start fcr1g17. One vLLM server per GPU holds merged_fcr1g17 (name start9b) and the adapter as a LoRA module
# (name rl9b), so both lines run at once on the same weights and engine. Harness harness_rs1 (the t1pubw form), stack lab27/t1w, sampling of the held-out reading.
# Tables: pair3_d1u_vs_fcr1g17_T1pubtrain.{md,json} (total, (a), (b), se circuits; se seeds, feasible counts), readouts, think table. Replay check: post_tr.sbatch (CPU).
# Exit codes: 0 measured; 3 inputs missing; 4 adapter; 5 files changed; 7 an episode failed twice; 25 vLLM; 75 TERM (resumable).
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; RUN=$R9/diag1_unpin_rl; EVD=${D1TR_EVAL:-$R9/d1tr_eval}; X=$R9/d1tr_ek
PF=$X/T1pub_train.jsonl; EV=$R9/rl9beval_orch/drc/rl9beval; NGPU=${NGPU:-4}
PY=$WO/envs/kshot/bin/python
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/d1tr_eval_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP; SPEC=$ORCH_TMP/start_plus_adapter
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
mkdir -p $ORCH_TMP $EVD/logs $EVD/tables
CHE=$WO/cache/home_r3b
[ -e $CHE/.seeded ] || { echo "ABORT: $CHE not seeded"; exit 3; }
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
LOG=$EVD/LOG.txt
log() { echo "$(date '+%F %T') [d1tr eval] $*" | tee -a $LOG; }
TERMD=0; trap 'TERMD=1' TERM; trap 'rm -rf $ORCH_TMP' EXIT
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}"
[ -f $RUN/DONE ] || { log "ABORT: $RUN/DONE missing"; exit 3; }
N=$(tr -dc 0-9 < $RUN/ckpt_tlc/latest_checkpointed_iteration.txt 2>/dev/null)
[ -n "$N" ] && [ "$N" -ge 1 ] || { log "ABORT: no checkpoint in $RUN/ckpt_tlc"; exit 3; }
[ "$(sha256sum < $PF | cut -c1-8)" = fa7ec0e6 ] && [ "$(wc -l < $PF)" -eq 9 ] || { log "ABORT: $PF is not sha256 fa7ec0e6 with 9 problems"; exit 5; }
[ "$(md5sum < $X/measure_orch_d1.sh | cut -d' ' -f1)" = "$(cat $X/measure_orch_d1.sh.md5)" ] || { log "ABORT: measure_orch_d1.sh changed"; exit 5; }
(cd $R9/harness_rs1 && md5sum -c --quiet $X/HARNESS_RS1.md5) || { log "ABORT: harness_rs1 fails HARNESS_RS1.md5"; exit 5; }
(cd $R9/lab27/t1w && md5sum -c --quiet $X/STACK_t1w.md5) || { log "ABORT: the stack t1w fails STACK_t1w.md5"; exit 5; }
unset START_MODEL START_ADAPTER START_NAME; source $RUN/START_USED.env
[ -s "${START_MODEL:?}/MERGE.json" ] || { log "ABORT: start weights $START_MODEL missing"; exit 4; }
ARM=d1u_qwen35_9b_g$N; SARM=fcr1_qwen35_9b_g17
SPS=(); URLS=""; MPS=()
stop_all() { local p; for p in "${MPS[@]}" "${SPS[@]}"; do kill -TERM -- -$p 2>/dev/null; done; sleep 15
             for p in "${MPS[@]}" "${SPS[@]}"; do kill -KILL -- -$p 2>/dev/null; done; SPS=(); MPS=(); }
trap 'stop_all; rm -rf $ORCH_TMP' EXIT
if [ ! -e $EVD/EVAL_DONE ]; then
  ( export DOPT_CODE=$R9/harness_rs1; source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
    export DOPT_CODE=$R9/harness_rs1 PYTHONPATH=$R9/harness_rs1 DOPT_AGFEAS=$R9/lab27/t1w/stack/agfeas AGF_TMP=$ORCH_TMP/agf OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1; mkdir -p $AGF_TMP
    $DOPT_PY $X/stack_check.py $PF $EVD/logs/stack_check.json ) > $EVD/logs/stack_check.log 2>&1 || { log "ABORT: solver check ($(tail -1 $EVD/logs/stack_check.log | cut -c1-300))"; exit 5; }
  log "solver check: $(tail -1 $EVD/logs/stack_check.log | cut -c1-200)"
  for m in meas meas_start; do mkdir -p $EVD/$m/state; touch $EVD/$m/state/T1pub.checked; done      # the client skips its own check, which reads NaN = NaN as a mismatch
  AD=$R9/d1u_eval/adapter_step$N       # converted by the held-out reading just before
  if [ ! -s $AD/adapter_model.safetensors ]; then
    AD=$EVD/adapter_step$N
    [ -s $AD/adapter_model.safetensors ] || env $PYHOME $PY -I $EV/src/convert_verl_lora.py $RUN/ckpt_tlc/global_step_$N/actor $AD --base $START_MODEL > $EVD/logs/convert.log 2>&1
  fi
  [ -s $AD/adapter_model.safetensors ] || { log "ABORT: no adapter of step $N ($(tail -1 $EVD/logs/convert.log 2>/dev/null | cut -c1-300))"; exit 4; }
  mkdir -p $SPEC
  $PY -I $X/spec_merge.py $AD $START_MODEL > $SPEC/MERGE.json || { log "ABORT: $AD is not a 248-module r64 adapter"; exit 4; }
  for g in $(seq 0 $((NGPU - 1))); do
    PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((g + 1)));
      exec setsid env $PYHOME $PY -m vllm.entrypoints.openai.api_server --model $START_MODEL \
        --served-model-name start9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
        --gpu-memory-utilization 0.90 --max-num-seqs 64 --enable-prefix-caching \
        --limit-mm-per-prompt '{"image":0,"video":0}' --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "rl9b=$AD" ) > $EVD/logs/vllm_g$g.log 2>&1 &
    SPS+=($!); URLS="${URLS:+$URLS,}http://127.0.0.1:$PORT/v1"
  done
  T0=$(date +%s)
  for U in ${URLS//,/ }; do
    until curl -sf "$U/models" 2>/dev/null | grep -q '"rl9b"'; do
      [ $TERMD -eq 0 ] || { log "TERM while vLLM started: stopped (resumable)"; exit 75; }
      for p in "${SPS[@]}"; do kill -0 $p 2>/dev/null || { log "ABORT: a vLLM server exited ($(grep -ihE 'error' $EVD/logs/vllm_g*.log | tail -2 | cut -c1-300))"; exit 25; }; done
      [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
      sleep 10
    done
  done
  log "vLLM ready on $START_MODEL + LoRA module $AD ($(( $(date +%s) - T0 )) s)"
  client() {   # OUT SERVED_NAME WEIGHTS METHOD TAG ON CKPT LABEL
    mkdir -p $1/logs
    N=d1tr M=$1 BASE_NAME=$2 MERGED=$3 URLS=$URLS CONC=27 SEED_PHASES="3" ARMS=sft FAMS=T1pub NO_BACKUP=1 NO_VERIFY=1 PF_T1pub=$PF \
      ARM_METHOD="$4" ARM_TAG="$5" ARM_ON="$6" ARM_CKPT="$7" ARM_LABEL="$8" setsid env $PYHOME bash $X/measure_orch_d1.sh >> $1/logs/measure.log 2>&1 &
    MPS+=($!)
  }
  client $EVD/meas rl9b $SPEC $ARM "d1u-step$N-adapter" "LoRA module on the start fcr1g17, $START_MODEL" "d1u step $N (diag1_unpin_rl/ckpt_tlc/global_step_$N/actor)" "d1u step $N, training circuits"
  client $EVD/meas_start start9b $START_MODEL $SARM "fcr1g17" "the d1u start, $START_MODEL" "fcr1g17 merged" "fcr1g17, training circuits"
  while kill -0 ${MPS[0]} 2>/dev/null || kill -0 ${MPS[1]} 2>/dev/null; do
    [ $TERMD -eq 0 ] || { log "TERM during the measurement: clients and servers stopped (resumable)"; exit 75; }
    sleep 10
  done
  R1=0; R2=0; wait ${MPS[0]} || R1=$?; wait ${MPS[1]} || R2=$?; MPS=()
  stop_all
  log "clients ended: d1u rc=$R1, fcr1g17 rc=$R2"
  [ $R1 -eq 0 ] || exit $R1
  [ $R2 -eq 0 ] || exit $R2
  touch $EVD/EVAL_DONE
fi
trap 'rm -rf $ORCH_TMP' EXIT
bash $X/readouts_tr.sh $EVD $ARM $SARM $N > $EVD/logs/readouts_tr.log 2>&1; log "readouts_tr.sh rc=$? ($(grep -c '^TABLE' $EVD/logs/readouts_tr.log) tables in $EVD/tables)"
JB=$(sbatch --parsable --export=HOME,USER,PATH,D1TR_EVD=$EVD -o $EVD/logs/post_job.out $X/post_tr.sbatch 2>&1); log "replay check: job $JB"
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/d1tr_eval keep >> $EVD/logs/backup.log 2>&1 && log "backed up (orchard/project/dopt_b1_9b/d1tr_eval)"
exit 0
