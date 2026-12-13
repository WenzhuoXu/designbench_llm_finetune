#!/bin/bash
# lab27 step 6, held-out measurement on T1pub only (coordinator 12-13 17:0x: "heldout.jsonl md5 0e77b22a, 4 circuits x 3
# seeds, paired seed by seed with cs3's stored T1pub episodes, S_B with the before/after-both-feasible split").
# eval_lab27s5.sh (step 5) with the step-6 paths, FAMS "T1pub", PF_T1pub = data/T1pub_heldout_0e77b22a.jsonl (drc
# t1pub/data/ord_0942/heldout.jsonl: Fan_SMC, Peng_ACBC, Peng_IAC, Sau_CFCC with `better` and `ordinary`), the measurement
# copy measure_orch_lab27s6.sh (harness lab27/t1c/harness_t1c and the T1pub solver stack; cs3's settings: format v2, B 40,
# think force-closed at 8,000, answer cap 1,024, k_recent 3, model-card sampling, solver check, verify), CONC 12 (all 12
# episodes at once, as cs3's run drc j3525), no cs3 step (cs3's 12 episodes are stored: cs3_ref/T1pub), readouts_s6.sh.
# The merge of base + the step-6 adapter (step6/work/run/final) into the node's local /tmp (merge_sft_adapter.py, 248
# modules); 4 TP1 vLLM 0.29.0 servers (one per GPU, max-num-seqs 64); per-decision checkpoints (a rerun resumes).
# TERM (the stage on chain USR1 or STOP): client and servers stopped, rc 75.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; S6=$R9/lab27/step6
T=${S6_WORK:-$S6/work}; MS=$T/meas
BASE=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a; EV=$R9/rl9beval_orch/drc/rl9beval
NGPU=${NGPU:-4}; CONC=${CONC:-12}; MAX_SEQS=${MAX_SEQS:-64}
PY=$WO/envs/kshot/bin/python
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/lab27s6_eval_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP; MERGED=$ORCH_TMP/merged
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
mkdir -p $ORCH_TMP $MS/logs
CHE=$WO/cache/home_r3b
[ -e $CHE/.seeded ] || { echo "ABORT: $CHE not seeded"; exit 2; }
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
LOG=$S6/LOG.txt
log() { echo "$(date '+%F %T') [lab27s6 eval] $*" | tee -a $LOG; }
TERMD=0; trap 'TERMD=1' TERM; trap 'rm -rf $ORCH_TMP' EXIT
MEAS=$S6/measure_orch_lab27s6.sh
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; $NGPU server(s), CONC $CONC per family"
[ -e $T/TRAIN_DONE ] && [ -s $T/run/final/adapter_model.safetensors ] || { log "ABORT: step-6 model not trained ($T)"; exit 3; }
[ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$(cat $MEAS.md5)" ] || { log "ABORT: $MEAS changed"; exit 5; }
if [ ! -e $MS/EVAL_DONE ]; then
  # merge base + step-6 adapter into node-local /tmp (key map dry run first; TERM is honoured while it runs)
  MC="env $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $BASE --adapter $T/run/final --out $MERGED --expect-modules 248"
  setsid bash -c "$MC --dry-run && exec $MC" > $MS/logs/merge_${SLURM_JOB_ID:-$$}.log 2>&1 &
  GP=$!
  while kill -0 $GP 2>/dev/null; do
    [ $TERMD -eq 0 ] || { kill -TERM -- -$GP 2>/dev/null; sleep 3; log "TERM during the merge: stopped (a rerun merges again)"; exit 75; }
    sleep 5
  done
  wait $GP || { log "ABORT: merge failed ($(tail -2 $MS/logs/merge_${SLURM_JOB_ID:-$$}.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  [ -s $MERGED/MERGE.json ] || { log "ABORT: merge wrote no MERGE.json"; exit 4; }
  log "merged into $MERGED: adapter sha1 $(sha1sum < $T/run/final/adapter_model.safetensors | cut -c1-12)"
  SPS=(); URLS=""; MP=""
  for g in $(seq 0 $((NGPU - 1))); do
    PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((g + 1)));
      exec setsid env $PYHOME $PY -m vllm.entrypoints.openai.api_server --model $MERGED \
        --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
        --gpu-memory-utilization 0.90 --max-num-seqs $MAX_SEQS --enable-prefix-caching \
        --limit-mm-per-prompt '{"image":0,"video":0}' ) > $MS/logs/vllm_g$g.log 2>&1 &
    SPS+=($!); URLS="${URLS:+$URLS,}http://127.0.0.1:$PORT/v1"
  done
  stop_all() { local p; [ -n "$MP" ] && kill -TERM -- -$MP 2>/dev/null; for p in "${SPS[@]}"; do kill -TERM -- -$p 2>/dev/null; done; sleep 15
               [ -n "$MP" ] && kill -KILL -- -$MP 2>/dev/null; for p in "${SPS[@]}"; do kill -KILL -- -$p 2>/dev/null; done; }
  trap 'stop_all; rm -rf $ORCH_TMP' EXIT
  T0=$(date +%s)
  for U in ${URLS//,/ }; do
    until curl -sf "$U/models" 2>/dev/null | grep -q '"rl9b"'; do
      [ $TERMD -eq 0 ] || { log "TERM while vLLM started: stopped (resumable)"; exit 75; }
      for p in "${SPS[@]}"; do kill -0 $p 2>/dev/null || { log "ABORT: a vLLM server exited ($(grep -ihE 'error' $MS/logs/vllm_g*.log | tail -2 | cut -c1-300))"; exit 25; }; done
      [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
      sleep 10
    done
  done
  log "vLLM ready ($(( $(date +%s) - T0 )) s; $(grep -hE 'GPU KV cache size' $MS/logs/vllm_g0.log | tail -1 | cut -c1-160))"
  N=s6 M=$MS MERGED=$MERGED URLS=$URLS CONC=$CONC SEED_PHASES="3" ARMS=sft FAMS="T1pub" PF_T1pub=$S6/data/T1pub_heldout_0e77b22a.jsonl NO_BACKUP=1 \
    setsid env $PYHOME bash $MEAS >> $MS/logs/measure.log 2>&1 &
  MP=$!
  while kill -0 $MP 2>/dev/null; do
    [ $TERMD -eq 0 ] || { log "TERM during the measurement: client and servers stopped (resumable)"; exit 75; }
    sleep 10
  done
  wait $MP; RC=$?
  stop_all; trap 'rm -rf $ORCH_TMP' EXIT
  log "measurement END rc=$RC ($(grep -E 'TABLE|done' $MS/LOG.txt 2>/dev/null | tail -1 | cut -c1-160))"
  [ $RC -eq 0 ] || exit $RC
  touch $MS/EVAL_DONE
  ~/bin/gbk.sh $MS orchard/home/lab27s6/meas keep >> $S6/logs/backup.log 2>&1 && log "meas backed up (orchard/home/lab27s6/meas)"
fi
bash $S6/readouts_s6.sh > $MS/logs/readouts_s6.log 2>&1
log "readouts_s6.sh rc=$? ($(grep -E "TABLE" $MS/logs/readouts_s6.log | tail -4 | tr "\n" " " | cut -c1-300))"
rm -rf $ORCH_TMP
exit 0
