#!/bin/bash
# cap1 held-out measurement, seeds 1-2 (coordinator 12-09 01:45, order 1). The armed seed-0 evaluation
# (wait_eval_cap1.sh -> eval_rl9b_cap1.sh N=20) runs as it is; this script reads none of its files while they run and
# adds seeds 1-2 from the same merged model (merged_cap$N) before anything removes it:
#   1. wait until meas_rl9b_cap$N/EVAL_DONE exists (seed 0 finished with rc 0) and eval_rl9b_cap1.sh has exited (its
#      Drive backup included); stop if the waiter and the eval have both ended without EVAL_DONE;
#   2. new dir meas_rl9b_cap${N}_s3 seeded with md5-checked copies of the 40 seed-0 episodes;
#   3. gpu4.lock (taken after seed 0 released it), vLLM on merged_cap$N with eval_rl9b_cap1.sh's flags (127.0.0.1,
#      served as rl9b);
#   4. code/measure_rl9b_cap.sh (md5 as eval_rl9b_cap1.sh checks) with M = the new dir and SEED_PHASES=3: dopt.cli llm
#      --seeds 3 skips the finished seed-0 episodes and runs seeds 1-2; CONC 10 per family, all settings unchanged;
#   5. stop vLLM, release the lock, Drive backup, then the three-seed table against cs3 (CPU, seed3/run_seed3.sh).
set -uo pipefail
W=/home/wxu/dopt_9b; E=$W/rl9beval; LOG=$W/LOG.txt
N=${N:-20}
PY=/storage/wenwenw/envs/vllm_drc/bin/python
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 TMPDIR=$W/tmp
export VLLM_CACHE_ROOT=$W/cache/vllm CUDA_CACHE_PATH=$W/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
MS=$E/meas_rl9b_cap$N; MERGED=$E/merged_cap$N; M=$E/meas_rl9b_cap${N}_s3; METHOD=b1cap1_qwen35_9b_g$N
MEAS=$E/code/measure_rl9b_cap.sh; MEAS_MD5=$(cat $E/code/measure_rl9b_cap.sh.md5 2>/dev/null)
mkdir -p $E/logs
log() { echo "$(date '+%F %T') [cap1 s12] $*" | tee -a $LOG >> $E/logs/eval_cap1_s12.log; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
gpu_free() { local u; u=$(gpu_used); while [ "${u:-99999}" -ge 5000 ]; do sleep 30; u=$(gpu_used); done; }
running() { pgrep -u $(id -u) -f "$1" > /dev/null; }
log "start: cap1 step $N seeds 1-2; waiting for $MS/EVAL_DONE (seed 0, eval_rl9b_cap1.sh)"
until [ -f $MS/EVAL_DONE ] && ! running 'rl9beval/eval_rl9b_cap1'; do
  if [ ! -f $MS/EVAL_DONE ] && ! running 'rl9beval/wait_eval_cap1' && ! running 'rl9beval/eval_rl9b_cap1'; then
    log "ABORT: the seed-0 evaluation ended without $MS/EVAL_DONE (logs/wait_cap.log, logs/eval_rl9b.log)"; exit 3
  fi
  sleep 300
done
log "seed 0 done ($(grep -E 'TABLE|done' $MS/LOG.txt 2>/dev/null | tail -1 | cut -c1-120))"
[ -s $MERGED/MERGE.json ] || { log "ABORT: $MERGED missing"; exit 4; }
[ -s $MEAS ] && [ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$MEAS_MD5" ] || { log "ABORT: $MEAS missing or changed"; exit 5; }
if [ ! -f $M/.seeded ]; then
  rm -rf $M.tmp; n=0
  for F in T1 T2 T3 T4; do
    D=$M.tmp/runs/sft/episodes_$F/$METHOD; mkdir -p $D
    for f in $MS/runs/sft/episodes_$F/$METHOD/*__s0.jsonl; do [ -s "$f" ] && cp -p "$f" $D/ && n=$((n + 1)); done
  done
  [ $n -eq 40 ] || { log "ABORT: $n seed-0 episodes in $MS (expected 40)"; exit 3; }
  (cd $MS/runs/sft && md5sum episodes_T*/$METHOD/*__s0.jsonl) > $M.tmp/SEED0.md5
  (cd $M.tmp/runs/sft && md5sum -c --quiet $M.tmp/SEED0.md5) || { log "ABORT: seed-0 copies differ from $MS"; exit 3; }
  touch $M.tmp/.seeded; mv $M.tmp $M
fi
log "seed-0 episodes in $M: 40 copies, md5 = $MS"
exec 9>"$W/gpu4.lock"
flock 9; sleep 10; gpu_free
ASHA=$(python3 -c "import json; print(json.load(open('$MERGED/MERGE.json'))['adapter_sha1'][:12])")
log "holding $W/gpu4.lock; merged $MERGED (cap1 step-$N adapter sha1 $ASHA), seeds 1-2"
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MERGED \
    --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.90 --max-num-seqs 48 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' ) > $E/logs/vllm_cap1_s12.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"rl9b"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $E/logs/vllm_cap1_s12.log | tail -2 | cut -c1-300))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
  sleep 10
done
log "vLLM ready ($(( $(date +%s) - T0 )) s) on 127.0.0.1:$PORT"
N=$N M=$M MERGED=$MERGED URLS=http://127.0.0.1:$PORT/v1 CONC=10 SEED_PHASES=3 ARMS=sft NO_BACKUP=1 \
  bash $MEAS >> $E/logs/measure_cap1_s12.log 2>&1
RC=$?
kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null
[ $RC -eq 0 ] && touch $M/EVAL_DONE
log "END rc=$RC ($(grep -E 'TABLE|done' $M/LOG.txt 2>/dev/null | tail -1 | cut -c1-160))"
exec 9>&-
~/bin/gbk.sh $M drc/home/dopt_9b/rl9beval/meas_rl9b_cap${N}_s3 keep >> $E/logs/backup_rl9b.log 2>&1 && log "meas_rl9b_cap${N}_s3 backed up"
[ $RC -eq 0 ] || exit $RC
ARM=cap1 MD=$M METHOD=$METHOD OUT=$M/seed3_vs_cs3 bash $E/seed3/run_seed3.sh >> $E/logs/seed3_cap1.log 2>&1
log "three-seed table vs cs3: rc=$? ($M/seed3_vs_cs3.md)"
~/bin/gbk.sh $M drc/home/dopt_9b/rl9beval/meas_rl9b_cap${N}_s3 keep >> $E/logs/backup_rl9b.log 2>&1
