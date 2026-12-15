#!/bin/bash
# eval_rs1k2.sh = eval_rs1k.sh (header below) for rs1k2: run dir dopt_b1_9b/rs1k2, output dopt_b1_9b/rs1k2_eval, arm
# rs1k2_qwen35_9b_g<N>, merged on the run's start (START_MODEL of rs1k2/START_USED.env; path of 12-14 23:55: lab27 step 8,
# merged_lab27s8). Main tables: against the stored reference episodes named in the start file (REF_NAME cs3, tables
# pair3_rs1k2_vs_cs3_<F>). Further references, one file each, read when the file exists at the readout (written
# before stage 98b runs; not in MD5SUMS_evalk2): rs1_prep/REF_PARENT_rs1k2.env = the held-out episodes of the run's
# start (lab27 step 8, measured on drc; tables pair3_rs1k2_vs_lab27s8_<F>) and rs1_prep/REF2_rs1k2.env = t4d1c step
# 38's T4 episodes (secondary table pair3_rs1k2_vs_t4d1cg38_T4). A reference file carries REF_NAME, START_REF_<F>
# and REF_FAMS (the families it has; default T4).
# eval_rs1k2.sh = eval_rs1.sh (header below) for rs1k2 (rs1k from the t4d1c step 38 start): run dir dopt_b1_9b/rs1k2, output
# dopt_b1_9b/rs1k2_eval, arm rs1k2_qwen35_9b_g<N>, readouts by readouts_rs1k2.sh. Same measurement script
# (rs1_prep/measure_orch_rs1.sh), held-out files (rs1_prep/heldout) and stored cs3 episodes (rs1_prep/start_ref/cs3).
# rs1k2 held-out measurement at the stop (coordinator's specification 12-13, item 7): "T1pub (4 circuits), T4 v4.2 (10
# problems) and T3 held-out, 3 seeds, paired with the start model's stored episodes, S_B with the before/after-both-
# feasible split; the stage's target is the before part."
# Run by the chain stage 98b_evalrs1k2_9b.sh on the chain job's 4 H100s after rs1k2/DONE:
#   1. the rs1k2 adapter of the last checkpoint (rs1k2/ckpt_gpg/global_step_N/actor) converted (convert_verl_lora.py) and
#      merged on the run's start model (rs1k2/START_USED.env; a step-6 start is merged again on a new node as stage 98a
#      does) into the node's local /tmp (merge_sft_adapter.py, 248 modules);
#   2. 4 TP1 vLLM 0.29.0 servers (one per GPU, max-num-seqs 64), rs1_prep/measure_orch_rs1.sh (cs3's settings: format
#      v2, B 40, think force-closed at 8,000, answer cap 1,024, k_recent 3, model-card sampling, solver check, verify)
#      on rs1_prep/heldout/{T1pub,T4,T3}.jsonl (T3 = heldout_ref20261213.jsonl, md5 3616ee6f), seeds 0-2, CONC 30 per family, per-decision checkpoints (a rerun resumes);
#   3. a family with no stored start-model episodes (START_REF_<F> empty in START_USED.env: the step-6 start has them
#      for T1pub only) is measured on the start model the same way (rs1k2_eval/meas_start);
#   4. readouts_rs1k2.sh: per-episode readouts and the three-seed paired S_B tables rs1k2 - start with the (a) / (b) split.
# TERM (the stage on chain USR1 or STOP): client and servers stopped, rc 75.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/rs1_prep; RUN=$R9/rs1k2; EVD=${RS1K2_EVAL:-$R9/rs1k2_eval}
BASE=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a; EV=$R9/rl9beval_orch/drc/rl9beval
NGPU=${NGPU:-4}; CONC=${CONC:-30}; MAX_SEQS=${MAX_SEQS:-64}
FAMS=${FAMS:-"T1pub T4 T3"}
PY=$WO/envs/kshot/bin/python
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/rs1k2_eval_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP; MERGED=$ORCH_TMP/merged
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
MS=$EVD/meas; MSS=$EVD/meas_start
mkdir -p $ORCH_TMP $EVD/logs $MS/logs
CHE=$WO/cache/home_r3b
[ -e $CHE/.seeded ] || { echo "ABORT: $CHE not seeded"; exit 2; }
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
LOG=$EVD/LOG.txt
log() { echo "$(date '+%F %T') [rs1k2 eval] $*" | tee -a $LOG; }
TERMD=0; trap 'TERMD=1' TERM; trap 'rm -rf $ORCH_TMP' EXIT
MEAS=$P/measure_orch_rs1.sh
J=${SLURM_JOB_ID:-$$}
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; $NGPU server(s), CONC $CONC per family, families $FAMS"
[ -f $RUN/DONE ] || { log "ABORT: $RUN/DONE missing (rs1k2 has not stopped)"; exit 3; }
N=$(tr -dc 0-9 < $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
[ -n "$N" ] && [ "$N" -ge 1 ] || { log "ABORT: no checkpoint in $RUN/ckpt_gpg"; exit 3; }
[ -s $RUN/START_USED.env ] || { log "ABORT: $RUN/START_USED.env missing"; exit 3; }
[ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$(cat $MEAS.md5)" ] || { log "ABORT: $MEAS changed"; exit 5; }
(cd $P/heldout && md5sum -c --quiet $P/HELDOUT.md5) || { log "ABORT: $P/heldout fails $P/HELDOUT.md5"; exit 5; }
unset START_MODEL START_ADAPTER START_ADAPTER_SHA1 START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3
source $RUN/START_USED.env
: "${START_MODEL:?START_USED.env: START_MODEL unset}"
START_NAME=${START_NAME:-start}
REF_NAME=${REF_NAME:-$START_NAME}
ARM=rs1k2_qwen35_9b_g$N; SARM=rs1k2start_qwen35_9b
A=$RUN/ckpt_gpg/global_step_$N/actor; AD=$EVD/adapter_step$N
FILES="model_world_size_4_rank_0.pt model_world_size_4_rank_1.pt model_world_size_4_rank_2.pt model_world_size_4_rank_3.pt lora_train_meta.json fsdp_config.json"
# families whose start-model episodes are measured here (no stored ones)
SFAMS=""
for F in $FAMS; do
  v="START_REF_$F"; d="${!v:-}"
  if [ -n "$d" ]; then
    [ "$(ls $d/*.jsonl 2>/dev/null | wc -l)" -ge 3 ] || { log "ABORT: $v=$d holds no episodes"; exit 3; }
  else SFAMS="${SFAMS:+$SFAMS }$F"; fi
done
log "rs1k2 step $N on start '$START_NAME' ($START_MODEL); reference episodes ('$REF_NAME'): stored for '$(for F in $FAMS; do v="START_REF_$F"; [ -n "${!v:-}" ] && printf '%s ' $F; done)', measured here for '${SFAMS:-none}'"

run_bg() {   # LOGFILE CMD...: runs in a session of its own; TERM is honoured while it runs (rc 75)
  local lf=$1; shift
  setsid "$@" > $lf 2>&1 &
  local gp=$!
  while kill -0 $gp 2>/dev/null; do
    [ $TERMD -eq 0 ] || { kill -TERM -- -$gp 2>/dev/null; sleep 3; log "TERM: stopped (a rerun resumes)"; exit 75; }
    sleep 5
  done
  wait $gp
}
SPS=(); URLS=""; MP=""
stop_all() { local p; [ -n "$MP" ] && kill -TERM -- -$MP 2>/dev/null; for p in "${SPS[@]}"; do kill -TERM -- -$p 2>/dev/null; done; sleep 15
             [ -n "$MP" ] && kill -KILL -- -$MP 2>/dev/null; for p in "${SPS[@]}"; do kill -KILL -- -$p 2>/dev/null; done; SPS=(); MP=""; }
trap 'stop_all; rm -rf $ORCH_TMP' EXIT
serve() {   # MODEL_DIR TAG: one TP1 server per GPU; sets URLS
  local model=$1 tag=$2 g PORT U p T0
  SPS=(); URLS=""
  for g in $(seq 0 $((NGPU - 1))); do
    PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((g + 1)));
      exec setsid env $PYHOME $PY -m vllm.entrypoints.openai.api_server --model $model \
        --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
        --gpu-memory-utilization 0.90 --max-num-seqs $MAX_SEQS --enable-prefix-caching \
        --limit-mm-per-prompt '{"image":0,"video":0}' ) > $EVD/logs/vllm_${tag}_g$g.log 2>&1 &
    SPS+=($!); URLS="${URLS:+$URLS,}http://127.0.0.1:$PORT/v1"
  done
  T0=$(date +%s)
  for U in ${URLS//,/ }; do
    until curl -sf "$U/models" 2>/dev/null | grep -q '"rl9b"'; do
      [ $TERMD -eq 0 ] || { log "TERM while vLLM started: stopped (resumable)"; exit 75; }
      for p in "${SPS[@]}"; do kill -0 $p 2>/dev/null || { log "ABORT: a vLLM server exited ($(grep -ihE 'error' $EVD/logs/vllm_${tag}_g*.log | tail -2 | cut -c1-300))"; exit 25; }; done
      [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
      sleep 10
    done
  done
  log "vLLM ready on $model ($(( $(date +%s) - T0 )) s; $(grep -hE 'GPU KV cache size' $EVD/logs/vllm_${tag}_g0.log | tail -1 | cut -c1-160))"
}
measure() {   # M MODEL_DIR FAMS METHOD TAG ON CKPT LABEL: the measurement client on the running servers
  local m=$1 model=$2 fams=$3 RC
  mkdir -p $m/logs
  N=rs1k2 M=$m MERGED=$model URLS=$URLS CONC=$CONC SEED_PHASES="3" ARMS=sft FAMS="$fams" NO_BACKUP=1 \
    PF_T1pub=$P/heldout/T1pub.jsonl PF_T4=$P/heldout/T4.jsonl PF_T3=$P/heldout/T3.jsonl \
    ARM_METHOD="$4" ARM_TAG="$5" ARM_ON="$6" ARM_CKPT="$7" ARM_LABEL="$8" \
    setsid env $PYHOME bash $MEAS >> $m/logs/measure.log 2>&1 &
  MP=$!
  while kill -0 $MP 2>/dev/null; do
    [ $TERMD -eq 0 ] || { log "TERM during the measurement: client and servers stopped (resumable)"; exit 75; }
    sleep 10
  done
  wait $MP; RC=$?; MP=""
  log "measurement of '$8' END rc=$RC ($(grep -E 'done|ABORT' $m/LOG.txt 2>/dev/null | tail -1 | cut -c1-160))"
  return $RC
}

if [ ! -e $MS/EVAL_DONE ] || { [ -n "$SFAMS" ] && [ ! -e $MSS/EVAL_DONE ]; }; then
  # ---- the start model on this node (a step-6 start lives in the node's /tmp)
  if [ -n "${START_ADAPTER:-}" ]; then
    ASHA=$(sha1sum < $START_ADAPTER/adapter_model.safetensors 2>/dev/null | cut -d' ' -f1)
    [ -n "$ASHA" ] && [ "$ASHA" = "${START_ADAPTER_SHA1:-}" ] || { log "ABORT: $START_ADAPTER sha1 '$ASHA' is not START_ADAPTER_SHA1"; exit 4; }
    if ! { [ -s $START_MODEL/MERGE.json ] && grep -q "${ASHA:0:12}" $START_MODEL/MERGE.json; }; then
      rm -rf $START_MODEL.tmp
      MC="env $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $BASE --adapter $START_ADAPTER --out $START_MODEL.tmp --expect-modules 248"
      log "merging the start adapter $START_ADAPTER (sha1 ${ASHA:0:12}) into $START_MODEL"
      run_bg $EVD/logs/merge_start_$J.log bash -c "$MC --dry-run && exec $MC" \
        && [ -s $START_MODEL.tmp/MERGE.json ] && rm -rf $START_MODEL && mv $START_MODEL.tmp $START_MODEL \
        || { log "ABORT: start merge failed ($(tail -2 $EVD/logs/merge_start_$J.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
    fi
  fi
  [ -s $START_MODEL/MERGE.json ] || { log "ABORT: start weights $START_MODEL/MERGE.json missing"; exit 4; }
fi
if [ ! -e $MS/EVAL_DONE ]; then
  # ---- the rs1k2 adapter: md5s of the 6 actor files, conversion, merge on the start model
  MD5=$EVD/ckpt_rs1k2_$N.md5
  if [ ! -s $MD5 ]; then
    (cd $A && md5sum $FILES) > $MD5.tmp && [ "$(wc -l < $MD5.tmp)" -eq 6 ] && mv $MD5.tmp $MD5 || { log "ABORT: md5 of $A failed"; exit 3; }
  fi
  (cd $A && md5sum -c --quiet $MD5) > $EVD/logs/ckpt_rs1k2_$N.log 2>&1 || { log "ABORT: $A changed since its md5s were taken"; exit 3; }
  if [ ! -s $AD/adapter_model.safetensors ]; then
    run_bg $EVD/logs/convert_rs1k2_$N.log env $PYHOME $PY -I $EV/src/convert_verl_lora.py $A $AD --base $START_MODEL
  fi
  [ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion failed ($(grep -v DeviceMesh $EVD/logs/convert_rs1k2_$N.log | tail -2 | tr '\n' ' ' | cut -c1-300))"; exit 3; }
  log "rs1k2 step $N converted: $(grep -v DeviceMesh $EVD/logs/convert_rs1k2_$N.log | tail -1 | cut -c1-240)"
  MC="env $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $START_MODEL --adapter $AD --out $MERGED --expect-modules 248"
  run_bg $EVD/logs/merge_rs1k2_$J.log bash -c "$MC --dry-run && exec $MC" \
    || { log "ABORT: merge failed ($(tail -2 $EVD/logs/merge_rs1k2_$J.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  [ -s $MERGED/MERGE.json ] || { log "ABORT: merge wrote no MERGE.json"; exit 4; }
  log "merged into $MERGED: rs1k2 adapter sha1 $(sha1sum < $AD/adapter_model.safetensors | cut -c1-12) on $START_MODEL"
  serve $MERGED rs1k2
  measure $MS $MERGED "$FAMS" $ARM "rs1k2-step$N-adapter" "merged on the rs1k2 start '$START_NAME', $START_MODEL" \
    "rs1k2 step $N (rs1k2/ckpt_gpg/global_step_$N/actor)" "rs1k2 step $N (RL stage 1 on T1pub, T4 v4.2, T3 from $START_NAME)"; RC=$?
  stop_all
  [ $RC -eq 0 ] || exit $RC
  touch $MS/EVAL_DONE
  rm -rf $MERGED
fi
if [ -n "$SFAMS" ] && [ ! -e $MSS/EVAL_DONE ]; then
  serve $START_MODEL start
  measure $MSS $START_MODEL "$SFAMS" $SARM "rs1k2-start" "the rs1k2 start '$START_NAME', $START_MODEL" \
    "rs1k2 start model '$START_NAME'" "rs1k2 start model ($START_NAME)"; RC=$?
  stop_all
  [ $RC -eq 0 ] || exit $RC
  touch $MSS/EVAL_DONE
fi
trap 'rm -rf $ORCH_TMP' EXIT
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/rs1k2_eval keep >> $EVD/logs/backup.log 2>&1 && log "episodes backed up (orchard/project/dopt_b1_9b/rs1k2_eval)"
N=$N ARM=$ARM SARM=$SARM FAMS="$FAMS" bash $P/readouts_rs1k2.sh > $EVD/logs/readouts_rs1k2.log 2>&1
log "readouts_rs1k2.sh rc=$? ($(grep -E "TABLE" $EVD/logs/readouts_rs1k2.log | tail -6 | tr "\n" " " | cut -c1-500))"
for RF in $P/REF_PARENT_rs1k2.env $P/REF2_rs1k2.env; do   # further references, one file each
  [ -s $RF ] || continue
  RT=$(basename $RF .env); RFAMS=$(unset REF_FAMS; source $RF; echo "${REF_FAMS:-T4}")
  N=$N ARM=$ARM SARM=$SARM FAMS="$RFAMS" START_ENV=$RF bash $P/readouts_rs1k2.sh > $EVD/logs/readouts_rs1k2_$RT.log 2>&1
  log "readouts_rs1k2.sh ($RT, families $RFAMS) rc=$? ($(grep -E "TABLE" $EVD/logs/readouts_rs1k2_$RT.log | tail -4 | tr "\n" " " | cut -c1-400))"
done
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/rs1k2_eval keep >> $EVD/logs/backup.log 2>&1 && log "tables backed up"
rm -rf $ORCH_TMP
exit 0
