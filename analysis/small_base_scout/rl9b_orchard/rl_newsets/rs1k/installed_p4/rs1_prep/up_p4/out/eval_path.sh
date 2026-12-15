#!/bin/bash
# eval_path.sh: the path's end-of-line reading (coordinator 12-15 18:30), run by the chain stage 98e_evalpath_9b.sh on
# the chain job's 4 H100s after t4d1p/DONE. The path is cs3 -> lab27 step 8 (SFT) -> rs1k2 (RL) -> t4d1p (RL on T4);
# this reads its last checkpoint on the held-out families stage 3 did not train on: T1pub (4 circuits), T3 (10
# problems), T2pub (10 problems), seeds 0-2, B 40. T4 is stage 98d's and is not measured here.
# = rs1_prep/eval_rs1k2.sh (stage 98b's measurement; built from it by up_p4/gen_p4.py) with: run dir dopt_b1_9b/t4d1p,
# output dopt_b1_9b/path_eval, arm t4d1p_qwen35_9b_g<N> (stage 98d's arm name), families T1pub T3 T2pub (PF_T2pub =
# lab27/step5/data/T2pub_v1_heldout_lab.jsonl, md5 d74694f2, the file lab27 step 5 and cs3 were measured on; harness_rs1
# carries the T2pub family, env.py equal to harness_r5's, XFOIL of dopt/solvers), and:
#   1. the t4d1p adapter of the last checkpoint converted and merged on the run's start (START_MODEL of
#      t4d1p/START_USED.env) into the node's /tmp, 4 TP1 vLLM servers, rs1_prep/measure_orch_rs1.sh with cs3's
#      settings (format v2, B 40, think force-closed at 8,000, answer cap 1,024, model-card sampling, solver check,
#      verify), CONC 30 per family, per-decision checkpoints (a rerun resumes);
#   2. T2pub has stored episodes of cs3 only (lab27/step5/cs3_ref/T2pub). The other two references of the reading
#      are measured here on T2pub the same way, from their merged weights on disk: rs1k2 step 17 (merged_rs1k2g17,
#      t4d1p's start; path_eval/meas_ref_rs1k2g17) and lab27 step 8 (merged_lab27s8; path_eval/meas_ref_lab27s8).
#      touch path_eval/SKIP_T2PUB_REFS leaves out the ones not yet started; a failed one is logged and the stage goes
#      on to the readouts;
#   3. t4d1p_prep/readouts_path.sh: tables against cs3, lab27 step 8 and rs1k2 step 17 (total, (a), (b), standard
#      errors, feasible counts, think-budget rate) into path_eval/tables; episodes and tables to Drive
#      (orchard/project/dopt_b1_9b/path_eval).
# TERM (the stage on chain USR1 or STOP): client and servers stopped, rc 75.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/rs1_prep; RUN=$R9/t4d1p; EVD=${PATH_EVAL:-$R9/path_eval}; TP=$R9/t4d1p_prep; T2PF=$R9/lab27/step5/data/T2pub_v1_heldout_lab.jsonl
BASE=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a; EV=$R9/rl9beval_orch/drc/rl9beval
NGPU=${NGPU:-4}; CONC=${CONC:-30}; MAX_SEQS=${MAX_SEQS:-64}
FAMS=${FAMS:-"T1pub T3 T2pub"}; REFS=${REFS-"rs1k2g17 lab27s8"}
PY=$WO/envs/kshot/bin/python
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/path_eval_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP; MERGED=$ORCH_TMP/merged
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
MS=$EVD/meas
mkdir -p $ORCH_TMP $EVD/logs $MS/logs
CHE=$WO/cache/home_r3b
[ -e $CHE/.seeded ] || { echo "ABORT: $CHE not seeded"; exit 2; }
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
LOG=$EVD/LOG.txt
log() { echo "$(date '+%F %T') [path eval] $*" | tee -a $LOG; }
TERMD=0; trap 'TERMD=1' TERM; trap 'rm -rf $ORCH_TMP' EXIT
MEAS=$P/measure_orch_rs1.sh
J=${SLURM_JOB_ID:-$$}
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; $NGPU server(s), CONC $CONC per family, families $FAMS"
[ -f $RUN/DONE ] || { log "ABORT: $RUN/DONE missing (t4d1p has not stopped)"; exit 3; }
N=$(tr -dc 0-9 < $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
[ -n "$N" ] && [ "$N" -ge 1 ] || { log "ABORT: no checkpoint in $RUN/ckpt_gpg"; exit 3; }
[ -s $RUN/START_USED.env ] || { log "ABORT: $RUN/START_USED.env missing"; exit 3; }
[ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$(cat $MEAS.md5)" ] || { log "ABORT: $MEAS changed"; exit 5; }
(cd $P/heldout && md5sum -c --quiet $P/HELDOUT.md5) || { log "ABORT: $P/heldout fails $P/HELDOUT.md5"; exit 5; }
[ "$(md5sum < $T2PF | cut -d' ' -f1)" = d74694f2d9a4860b7d93d4d8d2d93956 ] || { log "ABORT: $T2PF changed"; exit 5; }
unset START_MODEL START_ADAPTER START_ADAPTER_SHA1 START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3
source $RUN/START_USED.env
: "${START_MODEL:?START_USED.env: START_MODEL unset}"
START_NAME=${START_NAME:-start}
REF_NAME=${REF_NAME:-$START_NAME}
ARM=t4d1p_qwen35_9b_g$N
A=$RUN/ckpt_gpg/global_step_$N/actor; AD=$EVD/adapter_step$N
FILES="model_world_size_4_rank_0.pt model_world_size_4_rank_1.pt model_world_size_4_rank_2.pt model_world_size_4_rank_3.pt lora_train_meta.json fsdp_config.json"
ref_model() { case $1 in rs1k2g17) echo $R9/merged_rs1k2g17;; lab27s8) echo $R9/merged_lab27s8;; esac; }
ref_arm() { case $1 in rs1k2g17) echo rs1k2_qwen35_9b_g17;; lab27s8) echo lab27s8_qwen35_9b;; esac; }
case " $FAMS " in *" T2pub "*) :;; *) REFS="";; esac
log "t4d1p step $N on start '$START_NAME' ($START_MODEL); families $FAMS; T2pub also measured on '${REFS:-none}' (no stored episodes of them)"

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
  N=t4d1p M=$m MERGED=$model URLS=$URLS CONC=$CONC SEED_PHASES="3" ARMS=sft FAMS="$fams" NO_BACKUP=1 \
    PF_T1pub=$P/heldout/T1pub.jsonl PF_T3=$P/heldout/T3.jsonl PF_T2pub=$T2PF \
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

if [ ! -e $MS/EVAL_DONE ]; then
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
  # ---- the t4d1p adapter: md5s of the 6 actor files, conversion, merge on the start model
  MD5=$EVD/ckpt_t4d1p_$N.md5
  if [ ! -s $MD5 ]; then
    (cd $A && md5sum $FILES) > $MD5.tmp && [ "$(wc -l < $MD5.tmp)" -eq 6 ] && mv $MD5.tmp $MD5 || { log "ABORT: md5 of $A failed"; exit 3; }
  fi
  (cd $A && md5sum -c --quiet $MD5) > $EVD/logs/ckpt_t4d1p_$N.log 2>&1 || { log "ABORT: $A changed since its md5s were taken"; exit 3; }
  if [ ! -s $AD/adapter_model.safetensors ]; then
    run_bg $EVD/logs/convert_t4d1p_$N.log env $PYHOME $PY -I $EV/src/convert_verl_lora.py $A $AD --base $START_MODEL
  fi
  [ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion failed ($(grep -v DeviceMesh $EVD/logs/convert_t4d1p_$N.log | tail -2 | tr '\n' ' ' | cut -c1-300))"; exit 3; }
  log "t4d1p step $N converted: $(grep -v DeviceMesh $EVD/logs/convert_t4d1p_$N.log | tail -1 | cut -c1-240)"
  MC="env $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $START_MODEL --adapter $AD --out $MERGED --expect-modules 248"
  run_bg $EVD/logs/merge_t4d1p_$J.log bash -c "$MC --dry-run && exec $MC" \
    || { log "ABORT: merge failed ($(tail -2 $EVD/logs/merge_t4d1p_$J.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  [ -s $MERGED/MERGE.json ] || { log "ABORT: merge wrote no MERGE.json"; exit 4; }
  log "merged into $MERGED: t4d1p adapter sha1 $(sha1sum < $AD/adapter_model.safetensors | cut -c1-12) on $START_MODEL"
  serve $MERGED t4d1p
  measure $MS $MERGED "$FAMS" $ARM "t4d1p-step$N-adapter" "merged on the t4d1p start '$START_NAME', $START_MODEL" \
    "t4d1p step $N (t4d1p/ckpt_gpg/global_step_$N/actor)" "t4d1p step $N (path stage 3: RL on T4 from $START_NAME)"; RC=$?
  stop_all
  [ $RC -eq 0 ] || exit $RC
  touch $MS/EVAL_DONE
  rm -rf $MERGED
fi
for RN in $REFS; do   # T2pub on the references that have no stored T2pub episodes
  MR=$EVD/meas_ref_$RN
  [ -e $MR/EVAL_DONE ] && continue
  [ -e $EVD/SKIP_T2PUB_REFS ] && { log "path_eval/SKIP_T2PUB_REFS: T2pub not measured on '$RN'"; continue; }
  RM=$(ref_model $RN)
  [ -n "$RM" ] && [ -s $RM/MERGE.json ] || { log "reference '$RN': merged weights '$RM' missing; T2pub not measured on it"; continue; }
  serve $RM ref_$RN
  measure $MR $RM "T2pub" $(ref_arm $RN) "$RN-merged" "the merged weights $RM" "$RN ($RM)" "$RN (reference of the path reading, T2pub)"; RC=$?
  stop_all
  [ $RC -eq 0 ] && touch $MR/EVAL_DONE || log "reference '$RN' on T2pub: measurement rc=$RC; no table against it on T2pub"
done
trap 'rm -rf $ORCH_TMP' EXIT
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/path_eval keep >> $EVD/logs/backup.log 2>&1 && log "episodes backed up (orchard/project/dopt_b1_9b/path_eval)"
N=$N ARM=$ARM FAMS="$FAMS" bash $TP/readouts_path.sh > $EVD/logs/readouts_path.log 2>&1
log "readouts_path.sh rc=$? ($(grep -c '^TABLE' $EVD/logs/readouts_path.log) tables in $EVD/tables; $(grep -E 'not written|skipped' $EVD/logs/readouts_path.log | tr '\n' ' ' | cut -c1-400))"
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/path_eval keep >> $EVD/logs/backup.log 2>&1 && log "tables backed up"
rm -rf $ORCH_TMP
exit 0
