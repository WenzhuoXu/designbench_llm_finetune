#!/bin/bash
# cap4v (stage 65, 12-09): eval_orch_cap3.sh with the three-seed tables of code/run_seed3_orch_cap4v.sh (cap4v vs cs3 and vs cap3).
# eval_orch_cap3.sh (12-09, coordinator 10:50 item 3) = eval_orch_cap2.sh (the cap2 general-job measurement) with:
#   - run by the chain stage 63_evalcap3_9b.sh on the chain job's 4 H100s: NGPU 4 TP1 servers (one per GPU), CONC 30 per family
#     (seeds 0-2 of all 40 problems in flight at once, least-loaded dispatch per decision), WAIT_H 0 (cap3/DONE already there);
#   - TERM (the stage on chain USR1): measurement client and vLLM servers stopped, rc 75; a rerun skips convert / merge and the
#     measurement resumes from its per-decision checkpoints;
#   - three-seed tables by code/run_seed3_orch_cap3.sh (= run_seed3_orch_capS.sh with cap3's step as N3, so a cap3 that ended
#     before 68 by its progress rule is read from meas_rl9b_cap$N).
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; E=$R9/rl9beval_orch; DW=$E/drc; EV=$DW/rl9beval
STAGE=${STAGE:?STAGE unset}; N=${N:?N unset}
NGPU=${NGPU:-4}; CONC=${CONC:-30}; MAX_SEQS=${MAX_SEQS:-64}; WAIT_H=${WAIT_H:-0}
PY=$WO/envs/kshot/bin/python
R3M=$R9/merged_run3
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/rl9b_orch_${STAGE}_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
mkdir -p $ORCH_TMP $EV/logs $EV/expected
LOG=$E/LOG.txt
log() { echo "$(date '+%F %T') [orch $STAGE] $*" | tee -a $LOG >> $EV/logs/eval_orch.log; }
TERMD=0; trap 'TERMD=1' TERM
CK=$R9/$STAGE/ckpt_gpg; A=$CK/global_step_$N/actor
AD=$EV/adapters/${STAGE}_step$N; MERGED=$EV/merged_cap$N; MS=$EV/meas_rl9b_cap$N
MD5=$EV/expected/ckpt_cap$N.orch.md5; GMD5=$R9/rl9beval_expected/ckpt_cap$N.md5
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
(cd $A && md5sum -c --quiet $MD5) > $EV/logs/ckpt_cap$N.log 2>&1 || { log "ABORT: $A changed since its md5s were taken"; exit 3; }
[ -s $GMD5 ] && { cmp -s $MD5 $GMD5 && log "md5s = gcopy_capS.sh's ckpt_cap$N.md5" || log "NOTE: md5s differ from $GMD5"; }
log "$STAGE step $N: md5s of the 6 actor files taken ($MD5)"
(cd $R3M && sha1sum -c --quiet $EV/expected/merged_run3.SHA1SUMS) > $EV/logs/merged_run3_check.log 2>&1 \
  || { log "ABORT: $R3M differs from drc's merged_run3 sha1s ($EV/logs/merged_run3_check.log)"; exit 4; }
log "merged_run3 = drc's (4 shards + index sha1)"
if [ ! -s $AD/adapter_model.safetensors ]; then
  $PY -I $EV/src/convert_verl_lora.py $A $AD --base $R3M 2>&1 | grep -v DeviceMesh | tail -1 > $EV/logs/convert_cap$N.log
fi
[ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion failed ($EV/logs/convert_cap$N.log)"; exit 3; }
log "$STAGE step $N: $(tail -1 $EV/logs/convert_cap$N.log | cut -c1-300)"
if [ ! -s $MERGED/MERGE.json ]; then
  $PY -I $EV/src/merge_sft_adapter.py --base $R3M --adapter $AD --out $MERGED --expect-modules 248 --dry-run > $EV/logs/mapcheck_cap$N.log 2>&1 \
    || { log "ABORT: key map failed ($EV/logs/mapcheck_cap$N.log)"; exit 4; }
  log "key map: $(tail -1 $EV/logs/mapcheck_cap$N.log | cut -c1-200)"
  $PY -I $EV/src/merge_sft_adapter.py --base $R3M --adapter $AD --out $MERGED --expect-modules 248 > $EV/logs/merge_cap$N.log 2>&1 \
    || { log "ABORT: merge failed ($EV/logs/merge_cap$N.log)"; exit 4; }
fi
log "merged: $(tail -1 $EV/logs/merge_cap$N.log | cut -c1-200)"
[ $TERMD -eq 0 ] || { log "TERM before the servers started: stopped (resumable)"; exit 75; }

# ---- vLLM: one TP1 server per visible GPU
SPS=(); URLS=""; MP=""
for g in $(seq 0 $((NGPU - 1))); do
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((g + 1)));
    exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MERGED \
      --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
      --gpu-memory-utilization 0.90 --max-num-seqs $MAX_SEQS --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"video":0}' ) > $EV/logs/vllm_rl9b_cap${N}_g$g.log 2>&1 &
  SPS+=($!); URLS="${URLS:+$URLS,}http://127.0.0.1:$PORT/v1"
done
stop_all() { local p; [ -n "$MP" ] && kill -TERM -- -$MP 2>/dev/null; for p in "${SPS[@]}"; do kill -TERM -- -$p 2>/dev/null; done; sleep 15
             [ -n "$MP" ] && kill -KILL -- -$MP 2>/dev/null; for p in "${SPS[@]}"; do kill -KILL -- -$p 2>/dev/null; done; }
trap 'stop_all' EXIT
T0=$(date +%s)
for U in ${URLS//,/ }; do
  until curl -sf "$U/models" 2>/dev/null | grep -q '"rl9b"'; do
    [ $TERMD -eq 0 ] || { log "TERM while vLLM started: stopped (resumable)"; exit 75; }
    for p in "${SPS[@]}"; do kill -0 $p 2>/dev/null || { log "ABORT: a vLLM server exited ($(grep -ihE 'error' $EV/logs/vllm_rl9b_cap${N}_g*.log | tail -2 | cut -c1-300))"; exit 25; }; done
    [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
    sleep 10
  done
done
log "vLLM ready ($(( $(date +%s) - T0 )) s; $(grep -hE 'version [0-9]' $EV/logs/vllm_rl9b_cap${N}_g0.log | head -1 | grep -oE 'version [0-9.]+'); $(grep -hE 'GPU KV cache size|Maximum concurrency' $EV/logs/vllm_rl9b_cap${N}_g0.log | tail -2 | cut -c1-160 | tr '\n' ' '))"
N=$N M=$MS MERGED=$MERGED URLS=$URLS CONC=$CONC SEED_PHASES="3" ARMS=sft NO_BACKUP=1 \
  setsid bash $MEAS >> $EV/logs/measure_orch_cap$N.log 2>&1 &
MP=$!
while kill -0 $MP 2>/dev/null; do
  [ $TERMD -eq 0 ] || { log "TERM during the measurement: client and servers stopped (resumable)"; exit 75; }
  sleep 10
done
wait $MP; RC=$?
stop_all; trap - EXIT
[ $RC -eq 0 ] && touch $MS/EVAL_DONE
log "9B RL $STAGE step-$N eval END rc=$RC ($(grep -E 'TABLE|done' $MS/LOG.txt 2>/dev/null | tail -1 | cut -c1-160))"
~/bin/gbk.sh $MS orchard/project/dopt_b1_9b/rl9beval_orch/meas_rl9b_cap$N keep >> $EV/logs/backup_orch.log 2>&1 && log "meas_rl9b_cap$N backed up"
[ $RC -eq 0 ] || exit $RC
STAGE=$STAGE N4=$N N3C=$(tr -dc 0-9 < $R9/cap3/ckpt_gpg/latest_checkpointed_iteration.txt) bash $E/code/run_seed3_orch_cap4v.sh >> $EV/logs/seed3_$STAGE.log 2>&1
log "three-seed tables: rc=$? ($(ls $MS/seed3_*.md 2>/dev/null | xargs -n1 basename | tr '\n' ' '))"
~/bin/gbk.sh $MS orchard/project/dopt_b1_9b/rl9beval_orch/meas_rl9b_cap$N keep >> $EV/logs/backup_orch.log 2>&1 && log "tables backed up"
rm -rf $ORCH_TMP
