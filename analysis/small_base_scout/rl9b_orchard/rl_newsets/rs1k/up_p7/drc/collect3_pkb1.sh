#!/bin/bash
# pkb1 drc collection, part 3 (coordinator 12-17 02:30: use GPUs 0-3 too). GPUs 0-3 are 20 GB RTX 4000 Ada cards: the
# 16.8 GB bf16 model leaves no KV room on one card (part 2 aborted: KV -3.37 GiB), so they serve the same verified merge
# (merged_rs1k3g26, MERGE_OK) as ONE tensor-parallel server (TP 4). Every episode resumes from its per-decision .partial
# log (dopt/cli.py cmd_llm); the (problem, seed) units are split by problem, all units of a problem in one client:
#   GPU 4      T1pub 9 x 4 seeds; T4 new boards 1-40 x 2 seeds; T4 v4.2 boards (48) seed 0; T3 frames 1-25 x 2 seeds
#   GPUs 0-3   T3 frames 26-50 x 2 seeds (falls back to GPU 4 when the TP server is not up in 30 min or dies: its
#              client is rerun there and resumes from the partial logs)
# Client settings as collect_pkb1.sh. Stop time 2026-12-17 11:00. Writes coll/COLLECT_END3.
set -uo pipefail
W=/home/wxu/dopt_9b; P=$W/pkb1; H=$P/harness_rs1; MERGED=$P/merged_rs1k3g26; O=$P/coll; D=$P/data; S=$P/data/split
BASE=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a; PY=/storage/wenwenw/envs/vllm_drc/bin/python; METHOD=pkb1c_rs1k3g26
STOP=$(date -d "2026-12-17 11:00" +%s)
export HF_HOME=$W/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 TMPDIR=$W/tmp
export VLLM_CACHE_ROOT=$W/cache/vllm CUDA_CACHE_PATH=$W/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
log() { echo "$(date '+%F %T') [pkb1 collect3] $*" >> $O/logs/collect.log; }
echo $$ > $O/collect3.pid
gpu_used() { nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
[ -e $P/MERGE_OK ] || { log "ABORT: MERGE_OK missing"; exit 4; }
for f in t4new_a t4new_b t4old_0 t4old_1 t4old_4 t3_a t3_b; do [ -s $S/$f.jsonl ] || { log "ABORT: $S/$f.jsonl missing"; exit 4; }; done
cat $D/T4_new40_train.jsonl > $S/t4new_all.jsonl; cat $D/T4_v42_train48.jsonl > $S/t4old_all.jsonl
MSHA=$(sha1sum < $MERGED/model.safetensors-00001-of-00004.safetensors | cut -c1-12)
for g in 0 1 2 3 4; do eval "exec $((g + 3))>\"$W/gpu$g.lock\""; flock $((g + 3)); done
newport() { $PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
serve() {   # NAME DEVICES TP MEMUTIL MAXSEQS PORT
  ( unset PYTHONPATH LD_LIBRARY_PATH; export PATH=$(dirname $PY):$PATH CUDA_VISIBLE_DEVICES=$2
    exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MERGED --served-model-name rs1k3g26 \
      --host 127.0.0.1 --port $6 --dtype bfloat16 --max-model-len 131072 --tensor-parallel-size $3 \
      --gpu-memory-utilization $4 --max-num-seqs $5 --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"video":0}' ) > $O/logs/vllm_$1.log 2>&1 &
  echo $!
}
ready() { curl -sf "http://127.0.0.1:$1/v1/models" 2>/dev/null | grep -q '"rs1k3g26"'; }
PA=$(newport); SA=$(serve g4 4 1 0.80 64 $PA); echo $SA > $O/vllm_g4.pid
PB=$(newport); SB=$(serve tp4 0,1,2,3 4 0.90 48 $PB); echo $SB > $O/vllm_tp4.pid
CP=""; CB=""
trap 'for c in $CP $CB; do pkill -TERM -P $c 2>/dev/null; kill -TERM $c 2>/dev/null; done; kill -TERM -- -$SA -$SB 2>/dev/null; sleep 10; kill -KILL -- -$SA -$SB 2>/dev/null' EXIT
SOLV=/storage/wxu/dopt/solvers
export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh; export DOPT_CODE=$H PYTHONPATH=$H
export DOPT_AGFEAS=$W/t1pub/stack/agfeas AGF_TMP=$O/tmp_agf; mkdir -p $AGF_TMP
HPY=$DOPT_PY
client() {   # PORT FAM PROBLEMS SEEDS CONC TAG   (prints the client's pid)
  ( for TRY in 1 2 3; do
      $HPY -m dopt.cli llm --problems $3 --base-url http://127.0.0.1:$1/v1 --model rs1k3g26 \
        --tokenizer $BASE --method $METHOD \
        --actor-id "Qwen/Qwen3.5-9B@c2022362+lab27s8+rs1k2s17+t4d1ps36+rs1k3s26 (merged_rs1k3g26, drc merge = Orchard shards)" \
        --checkpoint "$MERGED shard1 sha1 $MSHA" --seeds $4 --concurrency $5 --think-budget 8000 --answer-cap 1024 \
        --max-model-len 131072 --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 \
        --no-token-ids --out $O/runs/episodes_$2 >> $O/logs/client3_$6.log 2>&1
      rc=$?
      echo "$(date '+%F %T') [pkb1 collect3] $6 try $TRY exit $rc" >> $O/logs/collect.log
      [ $rc = 0 ] && break
      [ $(date +%s) -lt $STOP ] || break
      sleep 30
    done ) > /dev/null 2>&1 &
  echo $!
}
T0=$(date +%s)
until ready $PA; do
  kill -0 $SA 2>/dev/null || { log "ABORT: vLLM on GPU 4 exited ($(grep -iE 'error' $O/logs/vllm_g4.log | tail -2 | cut -c1-300))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM on GPU 4 not ready in 30 min"; exit 25; }
  sleep 10
done
log "GPU 4 server ready ($(( $(date +%s) - T0 )) s), model $MERGED (shard 1 sha1 $MSHA = Orchard's)"
CP="$CP $(client $PA T1pub $D/T1pub_train.jsonl 4 36 t1pub)"
CP="$CP $(client $PA T4 $S/t4new_all.jsonl 2 40 t4new)"
CP="$CP $(client $PA T3 $S/t3_a.jsonl 2 30 t3_a)"
CP="$CP $(client $PA T4 $S/t4old_all.jsonl 1 16 t4old)"
log "GPU 4 clients started (pids$CP)"
TPUP=0
while :; do
  if [ $TPUP = 0 ] && [ -n "$SB" ]; then
    if ready $PB; then TPUP=1; CB=$(client $PB T3 $S/t3_b.jsonl 2 40 t3_b_tp4); log "TP 4 server (GPUs 0-3) ready ($(( $(date +%s) - T0 )) s): T3 frames 26-50 client pid $CB"
    elif ! kill -0 $SB 2>/dev/null || [ $(( $(date +%s) - T0 )) -ge 1800 ]; then
      log "TP 4 server not up ($(grep -iE 'error' $O/logs/vllm_tp4.log | tail -1 | cut -c1-250)); T3 frames 26-50 go to GPU 4"
      kill -TERM -- -$SB 2>/dev/null; SB=""; CP="$CP $(client $PA T3 $S/t3_b.jsonl 2 20 t3_b_g4)"
    fi
  fi
  if [ $TPUP = 1 ] && ! kill -0 $SB 2>/dev/null; then
    log "TP 4 server died; T3 frames 26-50 go to GPU 4 (resume from partial logs)"
    pkill -TERM -P $CB 2>/dev/null; kill -TERM $CB 2>/dev/null; CB=""; TPUP=2; SB=""
    CP="$CP $(client $PA T3 $S/t3_b.jsonl 2 20 t3_b_g4)"
  fi
  alive=0; for c in $CP $CB; do kill -0 $c 2>/dev/null && alive=$((alive + 1)); done
  [ $alive = 0 ] && { [ $TPUP != 0 ] || [ -z "$SB" ]; } && break
  if [ $(date +%s) -ge $STOP ]; then log "stop time reached; stopping clients"; break; fi
  sleep 60
done
for F in T4 T3 T1pub; do
  log "$F: $(ls $O/runs/episodes_$F/$METHOD/*.jsonl 2>/dev/null | wc -l) episode files, $(ls $O/runs/episodes_$F/$METHOD/*.partial 2>/dev/null | wc -l) partial"
done
touch $O/COLLECT_END3
log "END"
