#!/bin/bash
# 12-13 10:1x: T4 = the final v4.2 held-out file (data/T4_v42_heldout_final.jsonl, stdeval labels final, 10 problems incl.
# T4_board_0108); after the step-5 measurement, cs3 on T4_board_0108 x seeds 0-2 (measure_cs3_0108.sh) for the paired table.
# lab27 step 5, held-out measurement (coordinator 12-13: T4 v4.2 and T2pub held-out, harness_r5, paired with cs3).
# T2pub (coordinator 12-13 12:1x): PF_T2pub = data/T2pub_v1_heldout_lab.jsonl, the labelled held-out file (trace 12:02,
# sha256 46b3048a21b17da9: the earlier file plus witnesses_private.better on all ten, problems and order unchanged). eval_lab27s4.sh (step 4) with the step-5 paths, FAMS "T4 T2pub", the held-out files PF_T4 / PF_T2pub, the measurement copy measure_orch_lab27s5.sh (harness_r5) and readouts_s5.sh in place of tables_s4.sh: run
# by chain stage 80_evallab27s4_9b.sh on the chain job's 4 H100s after stage 79. The merge of base + the step-4 adapter
# (step4/work/run/final) is done here, into the node's local /tmp (merge_sft_adapter.py, 248 modules):
#   4 TP1 vLLM 0.29.0 servers (one per GPU, max-num-seqs 64), measure_orch_lab27s5.sh (measure_orch_lab27r5gen.sh with the arm
#   renamed lab27s5_qwen35_9b) with FAMS "T4 T2pub", seeds 0-2 of the 10 + 10 held-out problems, per-decision checkpoints (a
#   rerun resumes); then the Drive copy of the episodes and tables_s4.sh (three-seed paired table of steps 4, 3 and 2 against cs3, pair3_T4
#   format, on the current held-out T4 file heldout_rev2.jsonl).
# HOME of the merge, the servers and the measurement client is /project/community/wxu2/cache/home_r3b (seeded copies of
# ~/.triton, ~/.nv/ComputeCache, ~/.cache/flashinfer) with every cache there; gbk.sh keeps the real HOME.
# TERM (the stage on chain USR1 or STOP): client and servers stopped, rc 75.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; S5=$R9/lab27/step5
T=${S5_WORK:-$S5/work}; MS=$T/meas
BASE=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a; EV=$R9/rl9beval_orch/drc/rl9beval
NGPU=${NGPU:-4}; CONC=${CONC:-30}; MAX_SEQS=${MAX_SEQS:-64}
PY=$WO/envs/kshot/bin/python
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/lab27s5_eval_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP; MERGED=$ORCH_TMP/merged
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
mkdir -p $ORCH_TMP $MS/logs
CHE=$WO/cache/home_r3b
[ -e $CHE/.seeded ] || { echo "ABORT: $CHE not seeded"; exit 2; }
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
LOG=$S5/LOG.txt
log() { echo "$(date '+%F %T') [lab27s5 eval] $*" | tee -a $LOG; }
TERMD=0; trap 'TERMD=1' TERM; trap 'rm -rf $ORCH_TMP' EXIT
MEAS=$S5/measure_orch_lab27s5.sh
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; $NGPU server(s), CONC $CONC per family"
[ -e $T/TRAIN_DONE ] && [ -s $T/run/final/adapter_model.safetensors ] || { log "ABORT: step-5 model not trained ($T)"; exit 3; }
[ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$(cat $MEAS.md5)" ] || { log "ABORT: $MEAS changed"; exit 5; }
if [ ! -e $MS/EVAL_DONE ]; then
  # merge base + step-5 adapter into node-local /tmp (key map dry run first; TERM is honoured while it runs)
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
  N=s5 M=$MS MERGED=$MERGED URLS=$URLS CONC=$CONC SEED_PHASES="3" ARMS=sft FAMS="T4 T2pub" PF_T4=$S5/data/T4_v42_heldout_final.jsonl PF_T2pub=$S5/data/T2pub_v1_heldout_lab.jsonl NO_BACKUP=1 \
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
  ~/bin/gbk.sh $MS orchard/home/lab27s5/meas keep >> $S5/logs/backup.log 2>&1 && log "meas backed up (orchard/home/lab27s5/meas)"
fi
# cs3 on T4_board_0108 x seeds 0-2 (coordinator 12-13 10:1x): the final T4 v4.2 held-out file (stdeval labels 'final') holds
# T4_board_0108, which cs3's stored episodes (drc j3522) do not cover, and not T4_board_0060. One vLLM server on the first
# GPU with j3522's serving (base Qwen3.5-9B + the cs3 LoRA adapters/run3/final as sft9b_r3, max-num-seqs 48, utilisation
# .75), then measure_cs3_0108.sh (harness_r5, j3522's client settings). Per-decision checkpoints: a rerun resumes.
C8=$MS/cs3_0108; ADP3=$R9/adapters/run3/final
if [ ! -e $C8/DONE ]; then
  mkdir -p $C8/logs
  [ "$(sha1sum < $ADP3/adapter_model.safetensors | cut -c1-12)" = 072eadbc1d5d ] || { log "ABORT: $ADP3 is not cs3's adapter (sha1 072eadbc1d5d)"; exit 4; }
  G0=$(echo ${CUDA_VISIBLE_DEVICES:-0} | cut -d, -f1)
  for i in $(seq 1 30); do
    [ "$(nvidia-smi -i $G0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 5000 ] && break; sleep 10
  done
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$G0;
    exec setsid env $PYHOME $PY -m vllm.entrypoints.openai.api_server --model $BASE \
      --served-model-name base --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
      --gpu-memory-utilization 0.75 --max-num-seqs 48 --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"video":0}' \
      --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b_r3=$ADP3" ) > $C8/logs/vllm_cs3.log 2>&1 &
  CSP=$!; CMP=""
  stop_cs3() { [ -n "$CMP" ] && kill -TERM -- -$CMP 2>/dev/null; kill -TERM -- -$CSP 2>/dev/null; sleep 15
               [ -n "$CMP" ] && kill -KILL -- -$CMP 2>/dev/null; kill -KILL -- -$CSP 2>/dev/null; }
  trap 'stop_cs3; rm -rf $ORCH_TMP' EXIT
  T0=$(date +%s)
  until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"sft9b_r3"'; do
    [ $TERMD -eq 0 ] || { log "TERM while the cs3 server started: stopped (resumable)"; exit 75; }
    kill -0 $CSP 2>/dev/null || { log "ABORT: the cs3 vLLM server exited ($(grep -ihE 'error' $C8/logs/vllm_cs3.log | tail -2 | cut -c1-300))"; exit 25; }
    [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: cs3 vLLM not ready in 30 min"; exit 25; }
    sleep 10
  done
  log "cs3 vLLM ready on GPU $G0 ($(( $(date +%s) - T0 )) s): base + sft9b_r3 = $ADP3 (sha1 072eadbc1d5d)"
  URLS=http://127.0.0.1:$PORT/v1 M=$C8 PF=$S5/data/T4_v42_heldout_final_0108.jsonl ADAPTER=$ADP3 \
    setsid env $PYHOME bash $S5/measure_cs3_0108.sh >> $C8/logs/measure.log 2>&1 &
  CMP=$!
  while kill -0 $CMP 2>/dev/null; do
    [ $TERMD -eq 0 ] || { log "TERM during cs3 on T4_board_0108: client and server stopped (resumable)"; exit 75; }
    sleep 10
  done
  wait $CMP; RC=$?; CMP=""
  stop_cs3; trap 'rm -rf $ORCH_TMP' EXIT
  log "cs3 on T4_board_0108 END rc=$RC ($(tail -1 $C8/LOG.txt 2>/dev/null | cut -c1-160))"
  [ $RC -eq 0 ] || exit $RC
  touch $C8/DONE
  ~/bin/gbk.sh $C8 orchard/home/lab27s5/cs3_0108 keep >> $S5/logs/backup.log 2>&1 && log "cs3_0108 backed up (orchard/home/lab27s5/cs3_0108)"
fi
bash $S5/readouts_s5.sh > $MS/logs/readouts_s5.log 2>&1
log "readouts_s5.sh rc=$? ($(grep -E "TABLE" $MS/logs/readouts_s5.log | tail -4 | tr "\n" " " | cut -c1-300))"
rm -rf $ORCH_TMP
exit 0
