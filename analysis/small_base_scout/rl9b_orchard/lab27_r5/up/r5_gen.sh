#!/bin/bash
# lab27 ROUND 5, phase A (coordinator 12-13 02:0x): the states of round 5 come from the step-4 model's own episodes on the
# new family versions: T4 on v4.2 (stdeval train_prelim.jsonl: 50 problems, rev2 reading0 and ordinary, no `better`; train
# 0008 replaced by 0012) and T2pub (t2pub_v1/train.jsonl, 50 problems). r4_gen.sh with these changes: the step-4 adapter
# (lab27/step4/work/run/final; sha1 read by r5_merge.sh after step 4's run/DONE) merged into node-local
# /tmp/lab27r5_merged_lab27s4; the measurement copy measure_orch_lab27r5gen.sh (step 4's measure_orch_lab27s4.sh with the
# harness lab27/r5/harness_r5, where T4 is ThermalEnvR2 = the rev2 solver of record and T2pub is registered; table step
# off); FAMS "T4 T2pub" with both problem files; the seed-1/2 count looks in the method subdir. Everything else as round 4:
# 4 TP1 vLLM servers, dopt.cli llm --seeds 3 (seeds 0-2; the draw takes seeds 1 and 2), per-decision checkpoints (a rerun
# resumes), TERM: client and servers stopped, rc 75. Exit 0 = r5work/gen/GEN_DONE.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; L=$R9/lab27; R5=$L/r5; WK=$L/r5work
G=$WK/gen; MERGED=/tmp/lab27r5_merged_lab27s4
BASE=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a; EV=$R9/rl9beval_orch/drc/rl9beval
NGPU=${NGPU:-4}; CONC=${CONC:-150}; MAX_SEQS=${MAX_SEQS:-64}
PY=$WO/envs/kshot/bin/python
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/lab27r5_gen_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
mkdir -p $ORCH_TMP $G/logs
CHE=$WO/cache/home_r3b
[ -e $CHE/.seeded ] || { echo "ABORT: $CHE not seeded"; exit 2; }
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
LOG=$R5/LOG.txt
log() { echo "$(date '+%F %T') [lab27r5 gen] $*" | tee -a $LOG; }
TERMD=0; trap 'TERMD=1' TERM; trap 'rm -rf $ORCH_TMP' EXIT
MEAS=$R5/measure_orch_lab27r5gen.sh
PF_T4=$R5/data/T4_v42_train_prelim.jsonl; PF_T2pub=$R5/data/T2pub_v1_train.jsonl
[ -e $G/GEN_DONE ] && { log "GEN_DONE present: nothing to do"; exit 0; }
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; $NGPU server(s), CONC $CONC; problems T4 $PF_T4 ($(wc -l < $PF_T4)), T2pub $PF_T2pub ($(wc -l < $PF_T2pub))"
[ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$(cat $MEAS.md5)" ] || { log "ABORT: $MEAS changed"; exit 5; }
MERGE_LOGD=$G/logs MERGED=$MERGED setsid bash $R5/r5_merge.sh >> $G/logs/merge.log 2>&1 &
GP=$!
while kill -0 $GP 2>/dev/null; do
  [ $TERMD -eq 0 ] || { kill -TERM $GP 2>/dev/null; wait $GP; log "TERM during the merge: stopped (a rerun merges again)"; exit 75; }
  sleep 5
done
wait $GP; MRC=$?
[ $MRC -eq 0 ] || { log "ABORT: r5_merge.sh rc=$MRC ($(tail -1 $G/logs/merge.log | cut -c1-300))"; exit $MRC; }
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
N=r5gen M=$G MERGED=$MERGED URLS=$URLS CONC=$CONC SEED_PHASES="3" ARMS=sft FAMS="T4 T2pub" PF_T4=$PF_T4 PF_T2pub=$PF_T2pub NO_BACKUP=1 \
  setsid env $PYHOME bash $MEAS >> $G/logs/measure.log 2>&1 &
MP=$!
while kill -0 $MP 2>/dev/null; do
  [ $TERMD -eq 0 ] || { log "TERM during the episodes: client and servers stopped (resumable)"; exit 75; }
  sleep 10
done
wait $MP; RC=$?
stop_all; trap 'rm -rf $ORCH_TMP' EXIT
NT4=$(find $G/runs/sft/episodes_T4 -maxdepth 2 -name '*__s[12].jsonl' 2>/dev/null | wc -l)
NT2=$(find $G/runs/sft/episodes_T2pub -maxdepth 2 -name '*__s[12].jsonl' 2>/dev/null | wc -l)
log "episodes END rc=$RC; seed-1/2 episode files T4 $NT4, T2pub $NT2 ($(grep -E 'verify' $G/LOG.txt 2>/dev/null | tail -2 | cut -c1-120 | tr '\n' ' '))"
[ $RC -eq 0 ] || exit $RC
touch $G/GEN_DONE
~/bin/gbk.sh $G orchard/home/lab27r5/gen keep >> $R5/backup.log 2>&1 && log "gen backed up (orchard/home/lab27r5/gen)"
exit 0
