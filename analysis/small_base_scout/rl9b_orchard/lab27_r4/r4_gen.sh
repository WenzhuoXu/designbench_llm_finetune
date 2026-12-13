#!/bin/bash
# lab27 ROUND 4, phase A (coordinator 12-12 19:0x): the states of round 4 come from the step-3 model's own episodes.
# Rounds 1-3 drew their states from cs3's seed-0 episodes on the 50 v4 T4 train problems (pool_r3h_9b). Here the
# step-3 adapter (lab27/step3/work/run/final, sha1 3e5fd10398f7) is merged on base Qwen3.5-9B (r4_merge.sh, node-local
# /tmp/lab27r4_merged_lab27s3, reused by the collection on this node), served by 4 TP1 vLLM servers, and run on the same 50 v4 T4 train
# problems (dopt/data/families/v4/T4/train.jsonl) with the measurement harness and sampler of cs3's episodes
# (measure_orch_lab27r4gen.sh = step 3's measure_orch_lab27s3.sh with the problem file from PF_T4 and the table step off).
# dopt.cli llm --seeds 3 runs seeds 0-2; the draw (phase C) takes states from seeds 1 and 2 only, which no round used.
# Per-decision checkpoints: a rerun resumes. TERM: client and servers stopped, rc 75. Exit 0 = r4work/gen/GEN_DONE.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; L=$R9/lab27; R4=$L/r4; WK=$L/r4work
G=$WK/gen; MERGED=/tmp/lab27r4_merged_lab27s3; ADP=$L/step3/work/run/final; ADP_SHA1=3e5fd10398f7f6fb17bc6a95fa3012c9ace8654d
BASE=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a; EV=$R9/rl9beval_orch/drc/rl9beval
NGPU=${NGPU:-4}; CONC=${CONC:-150}; MAX_SEQS=${MAX_SEQS:-64}
PY=$WO/envs/kshot/bin/python
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/lab27r4_gen_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
mkdir -p $ORCH_TMP $G/logs
CHE=$WO/cache/home_r3b
[ -e $CHE/.seeded ] || { echo "ABORT: $CHE not seeded"; exit 2; }
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
LOG=$R4/LOG.txt
log() { echo "$(date '+%F %T') [lab27r4 gen] $*" | tee -a $LOG; }
TERMD=0; trap 'TERMD=1' TERM; trap 'rm -rf $ORCH_TMP' EXIT
MEAS=$R4/measure_orch_lab27r4gen.sh
PF=$WO/dopt/data/families/v4/T4/train.jsonl
[ -e $G/GEN_DONE ] && { log "GEN_DONE present: nothing to do"; exit 0; }
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; $NGPU server(s), CONC $CONC; problems $PF ($(wc -l < $PF))"
[ "$(sha1sum < $ADP/adapter_model.safetensors | cut -d' ' -f1)" = $ADP_SHA1 ] || { log "ABORT: $ADP is not the step-3 adapter $ADP_SHA1"; exit 3; }
[ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$(cat $MEAS.md5)" ] || { log "ABORT: $MEAS changed"; exit 5; }
MERGE_LOGD=$G/logs MERGED=$MERGED setsid bash $R4/r4_merge.sh >> $G/logs/merge.log 2>&1 &
GP=$!
while kill -0 $GP 2>/dev/null; do
  [ $TERMD -eq 0 ] || { kill -TERM $GP 2>/dev/null; wait $GP; log "TERM during the merge: stopped (a rerun merges again)"; exit 75; }
  sleep 5
done
wait $GP; MRC=$?
[ $MRC -eq 0 ] || { log "ABORT: r4_merge.sh rc=$MRC ($(tail -1 $G/logs/merge.log | cut -c1-300))"; exit $MRC; }
log "$(tail -1 $G/logs/merge.log)"
SPS=(); URLS=""; MP=""
for g in $(seq 0 $((NGPU - 1))); do
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((g + 1)));
    exec setsid env $PYHOME $PY -m vllm.entrypoints.openai.api_server --model $MERGED \
      --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
      --gpu-memory-utilization 0.90 --max-num-seqs $MAX_SEQS --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"video":0}' ) > $G/logs/vllm_g$g.log 2>&1 &
  SPS+=($!); URLS="${URLS:+$URLS,}http://127.0.0.1:$PORT/v1"
done
stop_all() { local p; [ -n "$MP" ] && kill -TERM -- -$MP 2>/dev/null; for p in "${SPS[@]}"; do kill -TERM -- -$p 2>/dev/null; done; sleep 15
             [ -n "$MP" ] && kill -KILL -- -$MP 2>/dev/null; for p in "${SPS[@]}"; do kill -KILL -- -$p 2>/dev/null; done; }
trap 'stop_all; rm -rf $ORCH_TMP' EXIT
T0=$(date +%s)
for U in ${URLS//,/ }; do
  until curl -sf "$U/models" 2>/dev/null | grep -q '"rl9b"'; do
    [ $TERMD -eq 0 ] || { log "TERM while vLLM started: stopped (resumable)"; exit 75; }
    for p in "${SPS[@]}"; do kill -0 $p 2>/dev/null || { log "ABORT: a vLLM server exited ($(grep -ihE 'error' $G/logs/vllm_g*.log | tail -2 | cut -c1-300))"; exit 25; }; done
    [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
    sleep 10
  done
done
log "vLLM ready ($(( $(date +%s) - T0 )) s)"
N=r4gen M=$G MERGED=$MERGED URLS=$URLS CONC=$CONC SEED_PHASES="3" ARMS=sft FAMS="T4" PF_T4=$PF NO_BACKUP=1 \
  setsid env $PYHOME bash $MEAS >> $G/logs/measure.log 2>&1 &
MP=$!
while kill -0 $MP 2>/dev/null; do
  [ $TERMD -eq 0 ] || { log "TERM during the episodes: client and servers stopped (resumable)"; exit 75; }
  sleep 10
done
wait $MP; RC=$?
stop_all; trap 'rm -rf $ORCH_TMP' EXIT
NEP=$(ls $G/runs/sft/episodes_T4 2>/dev/null | grep -c '__s[12]\.jsonl$')
log "episodes END rc=$RC; seed-1/2 episode files $NEP ($(grep -E 'verify' $G/LOG.txt 2>/dev/null | tail -1 | cut -c1-160))"
[ $RC -eq 0 ] || exit $RC
touch $G/GEN_DONE
~/bin/gbk.sh $G orchard/home/lab27r4/gen keep >> $R4/backup.log 2>&1 && log "gen backed up (orchard/home/lab27r4/gen)"
exit 0
