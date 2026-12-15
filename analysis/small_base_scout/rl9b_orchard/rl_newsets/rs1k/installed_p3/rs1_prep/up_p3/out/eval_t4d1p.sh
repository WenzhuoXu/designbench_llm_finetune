#!/bin/bash
# eval_t4d1p.sh = eval_t4d1c2.sh (header below) for path stage 3 (98c_t4d1p_9b): run dir dopt_b1_9b/t4d1p, its last
# checkpoint N, eval dir dopt_b1_9b/t4d1p_eval, arm t4d1p_qwen35_9b_g<N> (scorer arm t4d1pg<N>), merged on the run's
# start (t4d1p/START_USED.env). Two paired tables with the same three readings and the before / after-both-feasible
# split: against cs3's stored episodes, and against the run's actual start = START_NAME / START_REF_T4 of
# t4d1p/START_USED.env (rs1k2g<M>: stage 98b's 30 T4 episodes of rs1k2; lab27s8: step 8's 30 T4 episodes from drc,
# rs1_prep/start_ref/lab27s8/T4). Without the start's 30 episodes the second table is left out with a log line.
# Scorer, held-out file, measurement script and the cs3 side: unchanged (t4d1_prep, rs1_prep, dopt_b1_9b/t4d1_score).
# eval_t4d1c2.sh = eval_t4d1c.sh (header below) for the continuation of t4d1c (96_t4d1c2_9b): same run dir
# dopt_b1_9b/t4d1c, its last checkpoint N > 18 (t4d1c/CONT_FROM), eval dir dopt_b1_9b/t4d1c2_eval, arm
# t4d1c_qwen35_9b_g<N> (scorer arm t4d1cg<N>). Two paired tables with the same three readings and the before /
# after-both-feasible split: against cs3's stored episodes, and against t4d1c step 18's stored episodes of stage 92
# (t4d1c_eval/meas/runs/sft/episodes_T4/t4d1c_qwen35_9b_g18; scorer arm t4d1cg18, already scored in t4d1_score).
# eval_t4d1c.sh = eval_t4d1.sh (header below) for the cs3-start run: run dir dopt_b1_9b/t4d1c, tables in
# dopt_b1_9b/t4d1c_eval, arm t4d1c_qwen35_9b_g<N> (scorer arm t4d1cg<N>). Paired with cs3's stored episodes, which is
# both the run's start and the project's reference. Same scorer directory (dopt_b1_9b/t4d1_score).
# t4d1c held-out measurement at the stop (PLAN_t4disc_20261214.md "Held-out"): T4 v4.2, 10 problems x 3 seeds, paired
# with cs3's stored episodes rescored on CPU. Run by the chain stage 92_evalt4d1c_9b.sh on the chain job's 4 H100s after
# t4d1c/DONE:
#   1. the t4d1c adapter of the last checkpoint converted (convert_verl_lora.py) and merged on the run's start model
#      (t4d1c/START_USED.env; an rs1 start is merged again on a new node, merge_start_t4d1.sh) into the node's /tmp;
#   2. 4 TP1 vLLM servers, rs1_prep/measure_orch_rs1.sh (cs3's settings; harness_rs1) on the held-out file (md5
#      6b967bd3), seeds 0-2, per-decision checkpoints (a rerun resumes);
#   3. CPU: score_t4d1.sh (the stdeval session's t4d1_score.py, unchanged) on cs3's 30 stored episodes and on the 30
#      new ones: per arm raw / final-incumbent finish / best-class finished S_40, finishes and uncharged solves per
#      episode, sheets left; paired t4d1c - cs3 with the before / after-both-feasible split (target: part (b) of the
#      best-class reading); start_rule_t4d1.py adds the standard error over seeds to the target line.
# No cs3 run: cs3's side is its stored episodes. TERM: client and servers stopped, rc 75.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/t4d1_prep; RUN=$R9/t4d1p; EVD=${T4D1_EVAL:-$R9/t4d1p_eval}
source $P/SPEC.env
EV=$R9/rl9beval_orch/drc/rl9beval
NGPU=${NGPU:-4}; CONC=${CONC:-30}; MAX_SEQS=${MAX_SEQS:-64}
PY=$WO/envs/kshot/bin/python
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/t4d1p_eval_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP; MERGED=$ORCH_TMP/merged
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
MS=$EVD/meas
mkdir -p $ORCH_TMP $EVD/logs $MS/logs
CHE=$WO/cache/home_r3b
[ -e $CHE/.seeded ] || { echo "ABORT: $CHE not seeded"; exit 2; }
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
LOG=$EVD/LOG.txt
log() { echo "$(date '+%F %T') [t4d1p eval] $*" | tee -a $LOG; }
TERMD=0; trap 'TERMD=1' TERM; trap 'rm -rf $ORCH_TMP' EXIT
MEAS=$R9/rs1_prep/measure_orch_rs1.sh
J=${SLURM_JOB_ID:-$$}
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; $NGPU server(s), CONC $CONC"
[ -f $RUN/DONE ] || { log "ABORT: $RUN/DONE missing (t4d1p has not stopped)"; exit 3; }
N=$(tr -dc 0-9 < $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
[ -n "$N" ] && [ "$N" -ge 1 ] || { log "ABORT: no checkpoint in $RUN/ckpt_gpg"; exit 3; }
[ -s $RUN/START_USED.env ] || { log "ABORT: $RUN/START_USED.env missing"; exit 3; }
# the second table's reference = the run's actual start: its name and its stored held-out T4 episodes
REF2=$(unset START_NAME; source $RUN/START_USED.env; echo "${START_NAME:-start}")
X2=$(unset START_REF_T4; source $RUN/START_USED.env; echo "${START_REF_T4:-}")
[ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$(cat $MEAS.md5)" ] || { log "ABORT: $MEAS changed"; exit 5; }
[ "$(md5sum < $HELDOUT_T4 | cut -c1-8)" = "$HELDOUT_T4_MD5" ] || { log "ABORT: $HELDOUT_T4 md5 is not $HELDOUT_T4_MD5"; exit 5; }
[ "$(ls $CS3_T4/*.jsonl 2>/dev/null | wc -l)" -eq 30 ] || { log "ABORT: $CS3_T4 does not hold cs3's 30 episodes"; exit 3; }
ARM=t4d1p_qwen35_9b_g$N
A=$RUN/ckpt_gpg/global_step_$N/actor; AD=$EVD/adapter_step$N
FILES="model_world_size_4_rank_0.pt model_world_size_4_rank_1.pt model_world_size_4_rank_2.pt model_world_size_4_rank_3.pt lora_train_meta.json fsdp_config.json"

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

if [ ! -e $MS/EVAL_DONE ]; then
  M0=$(bash $P/merge_start_t4d1.sh $RUN/START_USED.env $EVD/logs/merge_start_$J.log) || { log "$M0"; exit 4; }
  unset START_MODEL START_NAME; source $RUN/START_USED.env; START_NAME=${START_NAME:-start}
  MD5=$EVD/ckpt_t4d1p_$N.md5
  if [ ! -s $MD5 ]; then
    (cd $A && md5sum $FILES) > $MD5.tmp && [ "$(wc -l < $MD5.tmp)" -eq 6 ] && mv $MD5.tmp $MD5 || { log "ABORT: md5 of $A failed"; exit 3; }
  fi
  (cd $A && md5sum -c --quiet $MD5) > $EVD/logs/ckpt_t4d1p_$N.log 2>&1 || { log "ABORT: $A changed since its md5s were taken"; exit 3; }
  if [ ! -s $AD/adapter_model.safetensors ]; then
    run_bg $EVD/logs/convert_t4d1p_$N.log env $PYHOME $PY -I $EV/src/convert_verl_lora.py $A $AD --base $START_MODEL
  fi
  [ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion failed ($(grep -v DeviceMesh $EVD/logs/convert_t4d1p_$N.log | tail -2 | tr '\n' ' ' | cut -c1-300))"; exit 3; }
  MC="env $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $START_MODEL --adapter $AD --out $MERGED --expect-modules 248"
  run_bg $EVD/logs/merge_t4d1p_$J.log bash -c "$MC --dry-run && exec $MC" \
    || { log "ABORT: merge failed ($(tail -2 $EVD/logs/merge_t4d1p_$J.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  [ -s $MERGED/MERGE.json ] || { log "ABORT: merge wrote no MERGE.json"; exit 4; }
  log "merged into $MERGED: t4d1p step $N adapter sha1 $(sha1sum < $AD/adapter_model.safetensors | cut -c1-12) on '$START_NAME' $START_MODEL"
  serve $MERGED t4d1p
  N=t4d1p M=$MS MERGED=$MERGED URLS=$URLS CONC=$CONC SEED_PHASES="3" ARMS=sft FAMS="T4" NO_BACKUP=1 PF_T4=$HELDOUT_T4 \
    ARM_METHOD="$ARM" ARM_TAG="t4d1p-step$N-adapter" ARM_ON="merged on the t4d1p start '$START_NAME', $START_MODEL" \
    ARM_CKPT="t4d1p step $N (t4d1p/ckpt_gpg/global_step_$N/actor)" ARM_LABEL="t4d1p step $N (T4 discrete-choice stage from $START_NAME)" \
    setsid env $PYHOME bash $MEAS >> $MS/logs/measure.log 2>&1 &
  MP=$!
  while kill -0 $MP 2>/dev/null; do
    [ $TERMD -eq 0 ] || { log "TERM during the measurement: client and servers stopped (resumable)"; exit 75; }
    sleep 10
  done
  wait $MP; RC=$?; MP=""
  log "measurement END rc=$RC ($(grep -E 'done|ABORT' $MS/LOG.txt 2>/dev/null | tail -1 | cut -c1-160))"
  stop_all
  [ $RC -eq 0 ] || exit $RC
  touch $MS/EVAL_DONE
  rm -rf $MERGED
fi
trap 'rm -rf $ORCH_TMP' EXIT
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/t4d1p_eval keep >> $EVD/logs/backup.log 2>&1 && log "episodes backed up (orchard/project/dopt_b1_9b/t4d1p_eval)"
# CPU scoring: cs3's stored episodes, then the stage's, paired (finishes shared with the start rule's, same directory)
export SCD=$R9/t4d1_score
X=$MS/runs/sft/episodes_T4/$ARM
[ "$(ls $X/*.jsonl 2>/dev/null | wc -l)" -eq 30 ] || { log "ABORT: $X does not hold 30 episodes"; exit 3; }
run_bg $EVD/logs/score_cs3.log bash $P/score_t4d1.sh cs3 "$CS3_T4/*.jsonl" || { log "ABORT: $(tail -1 $EVD/logs/score_cs3.log | cut -c1-300)"; exit 6; }
run_bg $EVD/logs/score_t4d1p.log bash $P/score_t4d1.sh t4d1pg$N "$X/*.jsonl" cs3 || { log "ABORT: $(tail -1 $EVD/logs/score_t4d1p.log | cut -c1-300)"; exit 6; }
mkdir -p $EVD/tables
cp $SCD/tables/score_cs3.md $SCD/tables/score_t4d1pg${N}_vs_cs3.md $EVD/tables/
cp $SCD/t4rev/finn/t4d1/score_cs3.json $SCD/t4rev/finn/t4d1/score_t4d1pg$N.json $SCD/t4rev/finn/t4d1/pair_t4d1pg${N}_cs3.json $EVD/tables/
python3 $P/start_rule_t4d1.py $SCD/t4rev/finn/t4d1 t4d1pg$N cs3 > $EVD/tables/target_t4d1pg${N}_vs_cs3.json 2> $EVD/logs/target.err
log "TABLE $EVD/tables/score_t4d1pg${N}_vs_cs3.md; target line: $(cut -c1-400 $EVD/tables/target_t4d1pg${N}_vs_cs3.json)"
# the same table against the run's actual start (START_USED.env: START_NAME, START_REF_T4)
if [ "$REF2" != cs3 ] && [ -n "$X2" ] && [ "$(ls $X2/*.jsonl 2>/dev/null | wc -l)" -eq 30 ]; then
run_bg $EVD/logs/score_$REF2.log bash $P/score_t4d1.sh $REF2 "$X2/*.jsonl" || { log "ABORT: $(tail -1 $EVD/logs/score_$REF2.log | cut -c1-300)"; exit 6; }
run_bg $EVD/logs/score_t4d1p_vs_$REF2.log bash $P/score_t4d1.sh t4d1pg$N "$X/*.jsonl" $REF2 || { log "ABORT: $(tail -1 $EVD/logs/score_t4d1p_vs_$REF2.log | cut -c1-300)"; exit 6; }
cp $SCD/tables/score_t4d1pg${N}_vs_$REF2.md $EVD/tables/
cp $SCD/t4rev/finn/t4d1/score_$REF2.json $SCD/t4rev/finn/t4d1/pair_t4d1pg${N}_$REF2.json $EVD/tables/
python3 $P/start_rule_t4d1.py $SCD/t4rev/finn/t4d1 t4d1pg$N $REF2 > $EVD/tables/target_t4d1pg${N}_vs_$REF2.json 2> $EVD/logs/target_$REF2.err
log "TABLE $EVD/tables/score_t4d1pg${N}_vs_$REF2.md; target line: $(cut -c1-400 $EVD/tables/target_t4d1pg${N}_vs_$REF2.json)"
else
  log "no table against the start: '$REF2' has no 30 stored held-out T4 episodes in '${X2:-START_REF_T4 unset}'"
fi
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/t4d1p_eval keep >> $EVD/logs/backup.log 2>&1 && log "tables backed up"
rm -rf $ORCH_TMP
exit 0
