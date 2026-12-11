#!/bin/bash
# cap5fv2 (stage 69, DRAFT 12-11, coordinator phase 2 item 8): eval_orch_cap4v.sh with the stage cap4v -> cap5fv2: the adapter is
# converted and merged on the stage-68 start model (the start pair in $R9/cap5fv2/SEEDED_FROM.json, its SHA1SUMS checked) instead
# of merged_run3; names carry cap5fv2_<N>; the measurement (code/measure_orch_cap5fv2.sh) runs T4 with the hand-off sentence; the
# tables pair cap5fv2 with the start's stored episodes and with cs3 (code/run_seed3_orch_cap5fv2.sh); the T4 episodes of both and
# PAIR.json go to gdrive:dopt_backup/orchard/project/dopt_b1_9b/stage69_cap5fv2/ for the finished-value scoring on trace.
# eval_orch_cap3.sh (12-09, coordinator 10:50 item 3) = eval_orch_cap2.sh (the cap2 general-job measurement) with:
#   - run by the chain stage 63_evalcap3_9b.sh on the chain job's 4 H100s: NGPU 4 TP1 servers (one per GPU), CONC 30 per family
#     (seeds 0-2 of all 40 problems in flight at once, least-loaded dispatch per decision), WAIT_H 0 (cap3/DONE already there);
#   - TERM (the stage on chain USR1): measurement client and vLLM servers stopped, rc 75; a rerun skips convert / merge and the
#     measurement resumes from its per-decision checkpoints;
#   - [cap5fv2] three-seed tables by code/run_seed3_orch_cap5fv2.sh: cap5fv2 and its start vs cs3, cap5fv2 vs its start.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; E=$R9/rl9beval_orch; DW=$E/drc; EV=$DW/rl9beval
STAGE=${STAGE:?STAGE unset}; N=${N:?N unset}
NGPU=${NGPU:-4}; CONC=${CONC:-30}; MAX_SEQS=${MAX_SEQS:-64}; WAIT_H=${WAIT_H:-0}
PY=$WO/envs/kshot/bin/python
SF=$R9/$STAGE/SEEDED_FROM.json                 # the stage-68 start pair, fixed before update 1
read -r START BASE_EP BASE_METH < <($PY -c "import json, sys; d = json.load(open(sys.argv[1])); print(d['start_model'], d['baseline_episodes'], d['baseline_method'])" $SF) \
  || { echo "$SF lacks the start pair"; exit 4; }
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/rl9b_orch_${STAGE}_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
mkdir -p $ORCH_TMP $EV/logs $EV/expected
LOG=$E/LOG.txt
log() { echo "$(date '+%F %T') [orch $STAGE] $*" | tee -a $LOG >> $EV/logs/eval_orch.log; }
TERMD=0; trap 'TERMD=1' TERM
CK=$R9/$STAGE/ckpt_gpg; A=$CK/global_step_$N/actor
AD=$EV/adapters/${STAGE}_step$N; MERGED=$EV/merged_cap5fv2_$N; MS=$EV/meas_rl9b_cap5fv2_$N
MD5=$EV/expected/ckpt_cap5fv2_$N.orch.md5; GMD5=$R9/rl9beval_expected/ckpt_cap5fv2_$N.md5
MEAS=$E/code/measure_orch_${STAGE}.sh
FILES="model_world_size_4_rank_0.pt model_world_size_4_rank_1.pt model_world_size_4_rank_2.pt model_world_size_4_rank_3.pt lora_train_meta.json fsdp_config.json"
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}: $STAGE step $N; $NGPU server(s), CONC $CONC per family, max-num-seqs $MAX_SEQS; GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | tr -s ' ' | tr '\n' ' ')"
[ -f $E/PREP_DONE ] || { log "ABORT: inputs not prepared ($E/PREP_DONE missing)"; exit 2; }
[ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$(cat $MEAS.md5)" ] || { log "ABORT: $MEAS changed"; exit 5; }

# ---- checkpoint: the stage's last step, md5s of the originals
T0=$(date +%s)
until [ -f $R9/$STAGE/DONE ] && [ "$(tr -dc 0-9 < $CK/latest_checkpointed_iteration.txt 2>/dev/null)" = "$N" ]; do
  [ $(( $(date +%s) - T0 )) -lt $(( WAIT_H * 3600 )) ] || { log "ABORT: $STAGE/DONE with step $N not there after $WAIT_H h"; exit 3; }
  sleep 60
done
log "$STAGE/DONE present, latest checkpoint $N"
if [ ! -s $MD5 ]; then
  (cd $A && md5sum $FILES) > $MD5.tmp && [ "$(wc -l < $MD5.tmp)" -eq 6 ] && mv $MD5.tmp $MD5 || { log "ABORT: md5 of $A failed"; exit 3; }
fi
(cd $A && md5sum -c --quiet $MD5) > $EV/logs/ckpt_cap5fv2_$N.log 2>&1 || { log "ABORT: $A changed since its md5s were taken"; exit 3; }
[ -s $GMD5 ] && { cmp -s $MD5 $GMD5 && log "md5s = gcopy_capS.sh's ckpt_cap5fv2_$N.md5" || log "NOTE: md5s differ from $GMD5"; }
log "$STAGE step $N: md5s of the 6 actor files taken ($MD5)"
(cd $START && sha1sum -c --quiet $START.SHA1SUMS) > $EV/logs/start_cap5fv2_check.log 2>&1 \
  || { log "ABORT: start model $START differs from $START.SHA1SUMS ($EV/logs/start_cap5fv2_check.log)"; exit 4; }
log "start model $START = its SHA1SUMS (stage-68 start pair; baseline episodes $BASE_EP, method $BASE_METH)"
if [ ! -s $AD/adapter_model.safetensors ]; then
  $PY -I $EV/src/convert_verl_lora.py $A $AD --base $START 2>&1 | grep -v DeviceMesh | tail -1 > $EV/logs/convert_cap5fv2_$N.log
fi
[ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion failed ($EV/logs/convert_cap5fv2_$N.log)"; exit 3; }
log "$STAGE step $N: $(tail -1 $EV/logs/convert_cap5fv2_$N.log | cut -c1-300)"
if [ ! -s $MERGED/MERGE.json ]; then
  $PY -I $EV/src/merge_sft_adapter.py --base $START --adapter $AD --out $MERGED --expect-modules 248 --dry-run > $EV/logs/mapcheck_cap5fv2_$N.log 2>&1 \
    || { log "ABORT: key map failed ($EV/logs/mapcheck_cap5fv2_$N.log)"; exit 4; }
  log "key map: $(tail -1 $EV/logs/mapcheck_cap5fv2_$N.log | cut -c1-200)"
  $PY -I $EV/src/merge_sft_adapter.py --base $START --adapter $AD --out $MERGED --expect-modules 248 > $EV/logs/merge_cap5fv2_$N.log 2>&1 \
    || { log "ABORT: merge failed ($EV/logs/merge_cap5fv2_$N.log)"; exit 4; }
fi
log "merged: $(tail -1 $EV/logs/merge_cap5fv2_$N.log | cut -c1-200)"
[ $TERMD -eq 0 ] || { log "TERM before the servers started: stopped (resumable)"; exit 75; }

# ---- vLLM: one TP1 server per visible GPU
SPS=(); URLS=""; MP=""
for g in $(seq 0 $((NGPU - 1))); do
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((g + 1)));
    exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MERGED \
      --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
      --gpu-memory-utilization 0.90 --max-num-seqs $MAX_SEQS --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"video":0}' ) > $EV/logs/vllm_rl9b_cap5fv2_${N}_g$g.log 2>&1 &
  SPS+=($!); URLS="${URLS:+$URLS,}http://127.0.0.1:$PORT/v1"
done
stop_all() { local p; [ -n "$MP" ] && kill -TERM -- -$MP 2>/dev/null; for p in "${SPS[@]}"; do kill -TERM -- -$p 2>/dev/null; done; sleep 15
             [ -n "$MP" ] && kill -KILL -- -$MP 2>/dev/null; for p in "${SPS[@]}"; do kill -KILL -- -$p 2>/dev/null; done; }
trap 'stop_all' EXIT
T0=$(date +%s)
for U in ${URLS//,/ }; do
  until curl -sf "$U/models" 2>/dev/null | grep -q '"rl9b"'; do
    [ $TERMD -eq 0 ] || { log "TERM while vLLM started: stopped (resumable)"; exit 75; }
    for p in "${SPS[@]}"; do kill -0 $p 2>/dev/null || { log "ABORT: a vLLM server exited ($(grep -ihE 'error' $EV/logs/vllm_rl9b_cap5fv2_${N}_g*.log | tail -2 | cut -c1-300))"; exit 25; }; done
    [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
    sleep 10
  done
done
log "vLLM ready ($(( $(date +%s) - T0 )) s; $(grep -hE 'version [0-9]' $EV/logs/vllm_rl9b_cap5fv2_${N}_g0.log | head -1 | grep -oE 'version [0-9.]+'); $(grep -hE 'GPU KV cache size|Maximum concurrency' $EV/logs/vllm_rl9b_cap5fv2_${N}_g0.log | tail -2 | cut -c1-160 | tr '\n' ' '))"
N=$N M=$MS MERGED=$MERGED START=$START BASE_EP=$BASE_EP BASE_METH=$BASE_METH URLS=$URLS CONC=$CONC SEED_PHASES="3" ARMS=sft NO_BACKUP=1 \
  setsid bash $MEAS >> $EV/logs/measure_orch_cap5fv2_$N.log 2>&1 &
MP=$!
while kill -0 $MP 2>/dev/null; do
  [ $TERMD -eq 0 ] || { log "TERM during the measurement: client and servers stopped (resumable)"; exit 75; }
  sleep 10
done
wait $MP; RC=$?
stop_all; trap - EXIT
[ $RC -eq 0 ] && touch $MS/EVAL_DONE
log "9B RL $STAGE step-$N eval END rc=$RC ($(grep -E 'TABLE|done' $MS/LOG.txt 2>/dev/null | tail -1 | cut -c1-160))"
~/bin/gbk.sh $MS orchard/project/dopt_b1_9b/rl9beval_orch/meas_rl9b_cap5fv2_$N keep >> $EV/logs/backup_orch.log 2>&1 && log "meas_rl9b_cap5fv2_$N backed up"
[ $RC -eq 0 ] || exit $RC
N5=$N MS=$MS BASE_EP=$BASE_EP BASE_METH=$BASE_METH bash $E/code/run_seed3_orch_cap5fv2.sh >> $EV/logs/seed3_$STAGE.log 2>&1
log "three-seed tables: rc=$? ($(ls $MS/seed3_*.md 2>/dev/null | xargs -n1 basename | tr '\n' ' '))"
~/bin/gbk.sh $MS orchard/project/dopt_b1_9b/rl9beval_orch/meas_rl9b_cap5fv2_$N keep >> $EV/logs/backup_orch.log 2>&1 && log "tables backed up"
# ---- T4 episode logs for the finished-value scoring on trace (stdeval): both arms of the pair + the pair's record
X=$EV/stage69_cap5fv2_$N; rm -rf $X; mkdir -p $X
cp -a $MS/runs/sft/episodes_T4 $X/episodes_T4_cap5fv2 && cp -a $BASE_EP/episodes_T4 $X/episodes_T4_start && cp -a $SF $X/SEEDED_FROM.json \
  && printf '{"stage": "cap5fv2", "step": %s, "arm_method": "b1cap5fv2_qwen35_9b_g%s", "start_method": "%s", "start_model": "%s", "start_episodes": "%s", "merged": "%s", "harness": "%s", "t4_handoff_text": true, "seeds": [0, 1, 2], "time": "%s"}\n' \
     "$N" "$N" "$BASE_METH" "$START" "$BASE_EP" "$MERGED" "$DW/repo_meas_cap5fv2" "$(date '+%FT%T')" > $X/PAIR.json \
  && (cd $X && find . -type f | sort | xargs md5sum) > $X.MD5 && mv $X.MD5 $X/MD5SUMS \
  || { log "ABORT: T4 episode bundle $X failed"; exit 6; }
~/bin/gbk.sh $X orchard/project/dopt_b1_9b/stage69_cap5fv2_$N keep >> $EV/logs/backup_orch.log 2>&1 || true
grep -q 'check=ok' <(tail -3 $EV/logs/backup_orch.log) && log "T4 episodes ($(ls $X/episodes_T4_cap5fv2/*/*.jsonl | wc -l) cap5fv2, $(ls $X/episodes_T4_start/*/*.jsonl | wc -l) start) at gdrive:dopt_backup/orchard/project/dopt_b1_9b/stage69_cap5fv2_$N" \
  || { log "ABORT: Drive copy of $X not confirmed ($EV/logs/backup_orch.log)"; exit 6; }
touch $X/BUNDLE_DONE
rm -rf $ORCH_TMP
