#!/bin/bash
# eval_cbd1.sh (cbd1, coordinator 12-22; SFT_GEMINI.md amendment 5): mfr1_prep/eval_mfr1.sh with every mfr1 name written
# cbd1 and ckpt_gpg written ckpt_cbd (cbd1_prep/make_eval_cbd1 in the build session). The stage's target: T4 paired
# finished S_40 total of cbd1 against M_RL = fcr1g17 (the run's start; the v4.2 finished scorer, t4d1_prep/score_t4d1.sh =
# t4d1_score) with (b) beside it; every family's raw tables beside it against fcr1g17, cbr1g7, pkb1g18 and cs3.
# eval_cbd1.sh (built by cbd1_s5/make_eval_cbd1.py from cbr1_prep/eval_cbr1.sh, coordinator 12-21, STAGE11_GEMINI.md
# section 3.6 and its gate: references fcr1g17 (the run's start, stage 98q's episodes), cbr1g7 (stage 98s's), pkb1g18
# (stage 98k's) and cs3; start weights merged_fcr1g17 on project storage. cbr1's header, names written cbd1:)
# eval_cbr1.sh (built by cbr1_prep/make_eval_cbr1.py from fcr1_prep/eval_fcr1.sh, coordinator 12-21, STAGE10_GEMINI.md
# section 3.6: references fcr1g17 (the run's start, stage 98q's episodes), pkb1g18 (stage 98k's) and cs3; start weights
# merged_fcr1g17 on project storage. fcr1's header, names written cbd1:)
# eval_fcr1.sh (built by fcr1_prep/make_eval_fcr1.py from exr1_prep/eval_exr1.sh, coordinator 12-20 09:20, STAGE9_GEMINI.md
# section 5; exr1's: from txr1_prep/eval_txr1.sh, coordinator 12-19 05:45, STAGE8_GEMINI.md 2.6; earlier: from pkb1_prep/eval_pkb1.sh, coordinator 12-17 23:00, STAGE7_GEMINI.md
# 2.6): references pkb1g18 (stage 98k's episodes, cbd1_s5/REFS_cbd1.env), pkb1g18 (stage 98i's) and cs3; the start weights
# merged_pkb1g18 are on project storage (START_ADAPTER unset). Primary reading (cbd1): T3 raw (b) S_40 against fcr1g17.
# the measurement of stage 98w_evalcbd1_9b = imp1_prep/eval_imp1.sh (stage 98i's) with every imp1 name
# written cbd1 (path stage 6, coordinator 12-17 00:30, STAGE6_GEMINI.md section 2.5): run dir dopt_b1_9b/cbd1, output
# dopt_b1_9b/cbd1e_eval, arm cbd1_qwen35_9b_g<N>, merged on the run's start (START_MODEL of cbd1/START_USED.env). One
# measurement of T4 (10 x 3), T1pub (4 x 3), T3 (10 x 3), T2pub (10 x 3) with rs1_prep/measure_orch_rs1.sh (harness_rs1).
# References: the run's actual start (REF_NAME, START_REF_<F> of the start file: its stored held-out episodes, stage
# 98i's imp1 episodes or, on the fallback, rs1k3g26's of stage 98g and t4d1pg36's T2pub of stage 98e) and cs3's.
# Tables: cbd1_s5/readouts_cbd1.sh (raw S_40: total, (a), (b), every family, both references); T4 also by the v4.2
# finished scorer (t4d1_prep/score_t4d1.sh, best-class finished S_40). The stage's reading by cbd1/VARIANT.yaml:
# variant A = T4 (b) of the best-class finished S_40 against the start; variant B = T1pub raw (b) against the start.
# Drive: orchard/project/dopt_b1_9b/cbd1e_eval. TERM (the stage on chain USR1 or STOP): client and servers stopped, rc 75.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/rs1_prep; RUN=$R9/cbd1e; EVD=${CBD1_EVAL:-$R9/cbd1e_eval}; I5=$R9/cbd1_s5e
T2PF=$R9/lab27/step5/data/T2pub_v1_heldout_lab.jsonl; T4P=$R9/t4d1_prep
BASE=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a; EV=$R9/rl9beval_orch/drc/rl9beval
NGPU=${NGPU:-4}; CONC=${CONC:-30}; MAX_SEQS=${MAX_SEQS:-64}
FAMS=${FAMS:-"T1pub T4 T3 T2pub"}
PY=$WO/envs/kshot/bin/python
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/cbd1e_eval_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP; MERGED=$ORCH_TMP/merged
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
MS=$EVD/meas; MSS=$EVD/meas_start
mkdir -p $ORCH_TMP $EVD/logs $MS/logs
CHE=$WO/cache/home_r3b
[ -e $CHE/.seeded ] || { echo "ABORT: $CHE not seeded"; exit 2; }
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
LOG=$EVD/LOG.txt
log() { echo "$(date '+%F %T') [cbd1 eval] $*" | tee -a $LOG; }
TERMD=0; trap 'TERMD=1' TERM; trap 'rm -rf $ORCH_TMP' EXIT
MEAS=$P/measure_orch_rs1.sh
J=${SLURM_JOB_ID:-$$}
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; $NGPU server(s), CONC $CONC per family, families $FAMS"
[ -f $RUN/DONE ] || { log "ABORT: $RUN/DONE missing (cbd1 has not stopped)"; exit 3; }
N=$(tr -dc 0-9 < $RUN/ckpt_cbd/latest_checkpointed_iteration.txt 2>/dev/null)
[ -n "$N" ] && [ "$N" -ge 1 ] || { log "ABORT: no checkpoint in $RUN/ckpt_cbd"; exit 3; }
[ -s $RUN/START_USED.env ] || { log "ABORT: $RUN/START_USED.env missing"; exit 3; }
[ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$(cat $MEAS.md5)" ] || { log "ABORT: $MEAS changed"; exit 5; }
(cd $P/heldout && md5sum -c --quiet $P/HELDOUT.md5) || { log "ABORT: $P/heldout fails $P/HELDOUT.md5"; exit 5; }
[ "$(md5sum < $T2PF | cut -d' ' -f1)" = d74694f2d9a4860b7d93d4d8d2d93956 ] || { log "ABORT: $T2PF changed"; exit 5; }
unset START_MODEL START_ADAPTER START_ADAPTER_SHA1 START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3 START_REF_T2pub T2PUB_REF_NAME
source $RUN/START_USED.env
source $I5/REFS_cbd1.env      # cbd1: the stored references (fcr1g17 = the start, cbr1g7, pkb1g18); START_ADAPTER unset
: "${START_MODEL:?START_USED.env: START_MODEL unset}"
START_NAME=${START_NAME:-start}
REF_NAME=${REF_NAME:-$START_NAME}
ARM=cbd1_qwen35_9b_g$N; SARM=cbd1start_qwen35_9b
A=$RUN/ckpt_cbd/global_step_$N/actor; AD=$EVD/adapter_step$N
FILES="model_world_size_4_rank_0.pt model_world_size_4_rank_1.pt model_world_size_4_rank_2.pt model_world_size_4_rank_3.pt lora_train_meta.json fsdp_config.json"
# families whose start-model episodes are measured here (no stored ones)
SFAMS=""
for F in $FAMS; do
  v="START_REF_$F"; d="${!v:-}"
  if [ -n "$d" ]; then
    [ "$(ls $d/*.jsonl 2>/dev/null | wc -l)" -ge 3 ] || { log "ABORT: $v=$d holds no episodes"; exit 3; }
  else SFAMS="${SFAMS:+$SFAMS }$F"; fi
done
log "cbd1 step $N on start '$START_NAME' ($START_MODEL); reference episodes ('$REF_NAME'): stored for '$(for F in $FAMS; do v="START_REF_$F"; [ -n "${!v:-}" ] && printf '%s ' $F; done)', measured here for '${SFAMS:-none}'"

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
  N=cbd1 M=$m MERGED=$model URLS=$URLS CONC=$CONC SEED_PHASES="3" ARMS=sft FAMS="$fams" NO_BACKUP=1 \
    PF_T1pub=$P/heldout/T1pub.jsonl PF_T4=$P/heldout/T4.jsonl PF_T3=$P/heldout/T3.jsonl PF_T2pub=$T2PF \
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
  # ---- the cbd1 adapter: md5s of the 6 actor files, conversion, merge on the start model
  MD5=$EVD/ckpt_cbd1_$N.md5
  if [ ! -s $MD5 ]; then
    (cd $A && md5sum $FILES) > $MD5.tmp && [ "$(wc -l < $MD5.tmp)" -eq 6 ] && mv $MD5.tmp $MD5 || { log "ABORT: md5 of $A failed"; exit 3; }
  fi
  (cd $A && md5sum -c --quiet $MD5) > $EVD/logs/ckpt_cbd1_$N.log 2>&1 || { log "ABORT: $A changed since its md5s were taken"; exit 3; }
  if [ ! -s $AD/adapter_model.safetensors ]; then
    run_bg $EVD/logs/convert_cbd1_$N.log env $PYHOME $PY -I $EV/src/convert_verl_lora.py $A $AD --base $START_MODEL
  fi
  [ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion failed ($(grep -v DeviceMesh $EVD/logs/convert_cbd1_$N.log | tail -2 | tr '\n' ' ' | cut -c1-300))"; exit 3; }
  log "cbd1 step $N converted: $(grep -v DeviceMesh $EVD/logs/convert_cbd1_$N.log | tail -1 | cut -c1-240)"
  MC="env $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $START_MODEL --adapter $AD --out $MERGED --expect-modules 248"
  run_bg $EVD/logs/merge_cbd1_$J.log bash -c "$MC --dry-run && exec $MC" \
    || { log "ABORT: merge failed ($(tail -2 $EVD/logs/merge_cbd1_$J.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  [ -s $MERGED/MERGE.json ] || { log "ABORT: merge wrote no MERGE.json"; exit 4; }
  log "merged into $MERGED: cbd1 adapter sha1 $(sha1sum < $AD/adapter_model.safetensors | cut -c1-12) on $START_MODEL"
  serve $MERGED cbd1
  measure $MS $MERGED "$FAMS" $ARM "cbd1-step$N-adapter" "merged on the cbd1 start '$START_NAME', $START_MODEL" \
    "cbd1 step $N (cbd1/ckpt_cbd/global_step_$N/actor)" "cbd1 step $N (path stage 5: circuits after feasibility, from $START_NAME)"; RC=$?
  stop_all
  [ $RC -eq 0 ] || exit $RC
  touch $MS/EVAL_DONE
  rm -rf $MERGED
fi
if [ -n "$SFAMS" ] && [ ! -e $MSS/EVAL_DONE ]; then
  serve $START_MODEL start
  measure $MSS $START_MODEL "$SFAMS" $SARM "cbd1-start" "the cbd1 start '$START_NAME', $START_MODEL" \
    "cbd1 start model '$START_NAME'" "cbd1 start model ($START_NAME)"; RC=$?
  stop_all
  [ $RC -eq 0 ] || exit $RC
  touch $MSS/EVAL_DONE
fi
trap 'rm -rf $ORCH_TMP' EXIT
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/cbd1e_eval keep >> $EVD/logs/backup.log 2>&1 && log "episodes backed up (orchard/project/dopt_b1_9b/cbd1e_eval)"
N=$N ARM=$ARM SARM=$SARM FAMS="$FAMS" bash $I5/readouts_cbd1.sh > $EVD/logs/readouts_cbd1.log 2>&1
log "readouts_cbd1.sh rc=$? ($(grep -c '^TABLE' $EVD/logs/readouts_cbd1.log) tables in $EVD/tables; $(grep -E 'not written|skipped' $EVD/logs/readouts_cbd1.log | tr '\n' ' ' | cut -c1-400))"
# T4 in the stage-98d form: the v4.2 scorer on the stage's 30 episodes, paired with cs3's and with the start's
X=$MS/runs/sft/episodes_T4/$ARM; SA=cbd1g$N; CS3_T4=$P/start_ref/cs3/T4
X2=${START_REF_T4:-$MSS/runs/sft/episodes_T4/$SARM}
t4score() {   # REFARM REFGLOB: scores the reference when it has no score file, then the stage's arm against it
  local ref=$1 rg=$2 L=$SCD/t4rev/finn/t4d1
  if [ ! -s $L/score_$ref.json ]; then
    run_bg $EVD/logs/score_$ref.log bash $T4P/score_t4d1.sh $ref "$rg" || { log "T4 scorer: $ref not scored ($(tail -1 $EVD/logs/score_$ref.log | cut -c1-300)); no v4.2 table against it"; return 1; }
  fi
  run_bg $EVD/logs/score_cbd1_vs_$ref.log bash $T4P/score_t4d1.sh $SA "$X/*.jsonl" $ref || { log "T4 scorer: $SA against $ref failed ($(tail -1 $EVD/logs/score_cbd1_vs_$ref.log | cut -c1-300))"; return 1; }
  cp $SCD/tables/score_${SA}_vs_$ref.md $L/score_$ref.json $L/score_$SA.json $L/pair_${SA}_$ref.json $EVD/tables/ \
    && python3 $T4P/start_rule_t4d1.py $L $SA $ref > $EVD/tables/target_${SA}_vs_$ref.json 2> $EVD/logs/target_$ref.err \
    && log "TABLE $EVD/tables/score_${SA}_vs_$ref.md; target line: $(cut -c1-400 $EVD/tables/target_${SA}_vs_$ref.json)" \
    || log "T4 scorer: tables of $SA against $ref not copied"
}
case " $FAMS " in *" T4 "*)
  export SCD=$R9/t4d1_score; mkdir -p $EVD/tables
  if [ "$(ls $X/*.jsonl 2>/dev/null | wc -l)" -eq 30 ]; then
    t4score cs3 "$CS3_T4/*.jsonl"
    if [ "$REF_NAME" != cs3 ] && [ "$(ls $X2/*.jsonl 2>/dev/null | wc -l)" -eq 30 ]; then t4score $REF_NAME "$X2/*.jsonl"
    else log "T4 scorer: no v4.2 table against the start: '$REF_NAME' has no 30 held-out T4 episodes in '$X2'"; fi
  else log "T4 scorer: $X does not hold 30 episodes; no v4.2 table"; fi ;;
esac
# the stage's reading (STAGE10_GEMINI.md 3.6): the primary target of cbd1/VARIANT.yaml (T3 (b) raw S_40) against the start, with se over
# problems and seeds; every family beside it against the start, pkb1g18 and cs3
log "stage reading: $(grep '^primary_target:' $RUN/VARIANT.yaml | cut -c1-200); tables pair3_cbd1_vs_${REF_NAME}_<F> (raw (b), (a)), score_${SA}_vs_${REF_NAME} (T4); also *_vs_cbr1g7_*, *_vs_pkb1g18_* and *_vs_cs3_*"
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/cbd1e_eval keep >> $EVD/logs/backup.log 2>&1 && log "episodes backed up (orchard/project/dopt_b1_9b/cbd1e_eval)"
N=$N ARM=$ARM SARM=$SARM FAMS="$FAMS" bash $I5/readouts_cbd1.sh > $EVD/logs/readouts_cbd1.log 2>&1
log "readouts_cbd1.sh rc=$? ($(grep -c '^TABLE' $EVD/logs/readouts_cbd1.log) tables in $EVD/tables; $(grep -E 'not written|skipped' $EVD/logs/readouts_cbd1.log | tr '\n' ' ' | cut -c1-400))"
# T4 in the stage-98d form: the v4.2 scorer on the stage's 30 episodes, paired with cs3's and with the start's
X=$MS/runs/sft/episodes_T4/$ARM; SA=cbd1g$N; CS3_T4=$P/start_ref/cs3/T4
X2=${START_REF_T4:-$MSS/runs/sft/episodes_T4/$SARM}
t4score() {   # REFARM REFGLOB: scores the reference when it has no score file, then the stage's arm against it
  local ref=$1 rg=$2 L=$SCD/t4rev/finn/t4d1
  if [ ! -s $L/score_$ref.json ]; then
    run_bg $EVD/logs/score_$ref.log bash $T4P/score_t4d1.sh $ref "$rg" || { log "T4 scorer: $ref not scored ($(tail -1 $EVD/logs/score_$ref.log | cut -c1-300)); no v4.2 table against it"; return 1; }
  fi
  run_bg $EVD/logs/score_cbd1_vs_$ref.log bash $T4P/score_t4d1.sh $SA "$X/*.jsonl" $ref || { log "T4 scorer: $SA against $ref failed ($(tail -1 $EVD/logs/score_cbd1_vs_$ref.log | cut -c1-300))"; return 1; }
  cp $SCD/tables/score_${SA}_vs_$ref.md $L/score_$ref.json $L/score_$SA.json $L/pair_${SA}_$ref.json $EVD/tables/ \
    && python3 $T4P/start_rule_t4d1.py $L $SA $ref > $EVD/tables/target_${SA}_vs_$ref.json 2> $EVD/logs/target_$ref.err \
    && log "TABLE $EVD/tables/score_${SA}_vs_$ref.md; target line: $(cut -c1-400 $EVD/tables/target_${SA}_vs_$ref.json)" \
    || log "T4 scorer: tables of $SA against $ref not copied"
}
case " $FAMS " in *" T4 "*)
  export SCD=$R9/t4d1_score; mkdir -p $EVD/tables
  if [ "$(ls $X/*.jsonl 2>/dev/null | wc -l)" -eq 30 ]; then
    t4score cs3 "$CS3_T4/*.jsonl"
    if [ "$REF_NAME" != cs3 ] && [ "$(ls $X2/*.jsonl 2>/dev/null | wc -l)" -eq 30 ]; then t4score $REF_NAME "$X2/*.jsonl"
    else log "T4 scorer: no v4.2 table against the start: '$REF_NAME' has no 30 held-out T4 episodes in '$X2'"; fi
  else log "T4 scorer: $X does not hold 30 episodes; no v4.2 table"; fi ;;
esac
# the stage's reading (STAGE11_GEMINI.md 3.6): T3 raw (b) S_40 against fcr1g17 with se over problems and seeds; every
# family beside it against fcr1g17, cbr1g7, pkb1g18 and cs3 (T1pub (a) per circuit in its tables); think_<F>.txt
log "stage reading (amendment 5): T4 paired finished S_40 total against ${REF_NAME} (M_RL), $EVD/tables/score_${SA}_vs_${REF_NAME}.md and target_${SA}_vs_${REF_NAME}.json, (b) beside it; raw tables: beside it pair3_cbd1_vs_${REF_NAME}_T1pub ((a) per circuit), score_${SA}_vs_${REF_NAME} (T4), pair3_cbd1_vs_${REF_NAME}_T3, pair3_cbd1_vs_${REF_NAME}_T2pub; also *_vs_cbr1g7_*, *_vs_pkb1g18_* and *_vs_cs3_*"
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/cbd1e_eval keep >> $EVD/logs/backup.log 2>&1 && log "tables backed up"
rm -rf $ORCH_TMP
exit 0
