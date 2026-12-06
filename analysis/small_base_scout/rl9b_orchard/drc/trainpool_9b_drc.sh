#!/bin/bash
# 9B train-pool episodes on drc GPU 4: shards 2-7 of 8, plus every trace shard trace has not started by the time drc is
# ready (coordinator 12-06: drc GPU 4 right after the round-3 evaluation, ahead of Qwen4; drc takes every shard trace
# has not started; no shard runs in two places). Trace runs its shards on the one A40 its biosimmlab QoS allows us.
#   - Shard hand-over: once this job holds GPU 4 it writes gdrive:dopt_backup/$REL/DRC_READY; trace's
#     arbitrate_shards.sh cancels each trace array task still PENDING (scancel --state=PENDING, confirmed by sacct)
#     and writes the final list to gdrive:dopt_backup/$REL/SHARDS, which this job runs (kept in $OUTD/SHARDS).
#   - Settings and method as trainpool_9b_trace_shard.sh / trainpool_9b_orchard.sh: format v2, B 40, think 8,000
#     force-closed, answer cap 1,024, k_recent 3, T 1.0 / top-p .95 / top-k 20 / presence 1.5, max-model-len 131072,
#     method cs3_qwen35_9b_merged, seed 0, decisions checkpointed (a restart resumes).
#   - Weights: the trace merge of run3/final (byte-identical to Orchard's merged_run3 in all weight/config/tokenizer
#     files), fetched from gdrive:dopt_backup/trace/scratch/dopt/b1/merged_run3, checked file by file against SHA1SUMS.
#   - Harness: ~/dopt_9b/repo_meas (its dopt/*.py + FORMAT_V2 tree = trace's 55159df harness, checked below); solvers
#     and pinned numerics as dopt9b_measure_r3.sh ($SOLV/env.sh + env_pinned.sh).
#   - vLLM 0.29.0 (vllm_drc env), one server, VLLM_USE_FLASHINFER_SAMPLER=0 (as the trace shards and the drc
#     evaluations); max-num-seqs 96 (48 if the server does not come up with 96); episodes at once = half the problems
#     (2 waves; ~2M KV tokens on the 96 GB card), at most max-num-seqs.
#   - GPU 4: waits on ~/dopt_9b/gpu4.lock now. dopt9b_eval_r3.sh writes meas_r3/EVAL_DONE and releases the lock a
#     moment later; Qwen4's eval_q4.sh polls EVAL_DONE every 120 s before it asks for the lock, so this job goes first.
#     The lock is released as soon as the client ends; then the episodes go to gdrive:dopt_backup/$REL (+ DONE),
#     where trace's final job (trainpool_9b_trace_final.sh) fetches them for verify, score and the pool build.
set -uo pipefail
W=/home/wxu/dopt_9b
T=/storage/wxu/dopt9b_tp
SOLV=/storage/wxu/dopt/solvers
H=$W/repo_meas
V4=/storage/wxu/dopt/data/families/v4
PYV=/storage/wenwenw/envs/vllm_drc/bin/python
MERGED=$T/merged_run3
D=gdrive:dopt_backup/trace/scratch/dopt/b1
OUTD=$T/run
REL=drc/storage/dopt9b_tp/run
BASE_SHARDS="2 3 4 5 6 7"; K=8
METHOD=cs3_qwen35_9b_merged
SHF=$OUTD/SHARDS
mkdir -p $OUTD/logs $OUTD/episodes $T/tmp
log() { echo "=== $(date '+%F %T') [drc tp] $*" | tee -a $OUTD/LOG.txt; }
export TMPDIR=$T/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
gpu_free() { local u; u=$(gpu_used); while [ "${u:-99999}" -ge 5000 ]; do sleep 30; u=$(gpu_used); done; }

TREE=$(cd $H/dopt && find . -name '*.py' -o -name 'FORMAT_V2' | LC_ALL=C sort | xargs sha1sum | sha1sum | cut -c1-8)
[ "$TREE" = eef0d7c3 ] || { log "ABORT: $H/dopt tree $TREE is not the 55159df harness (eef0d7c3)"; exit 3; }
log "start (shards: $([ -s $SHF ] && cat $SHF || echo "$BASE_SHARDS + the trace shards not started when GPU 4 is ours"))"

# ---- the trace merge, sha1-checked
if [ ! -s $MERGED/MERGE.json ]; then
  waited=0
  until rclone copyto $D/merged_run3.SHA1SUMS $T/merged_run3.SHA1SUMS --contimeout 30s --timeout 120s 2>/dev/null \
        && [ -s $T/merged_run3.SHA1SUMS ]; do
    [ $waited -ge 240 ] && { log "ABORT: $D/merged_run3.SHA1SUMS missing after $waited min"; exit 2; }
    sleep 120; waited=$((waited + 2))
  done
  mkdir -p $MERGED.fetch
  rclone copy $D/merged_run3 $MERGED.fetch --transfers 4 --contimeout 30s --timeout 600s --retries 5 >> $OUTD/logs/fetch.log 2>&1 \
    || { log "ABORT: fetch of merged_run3 failed"; exit 2; }
  (cd $MERGED.fetch && sha1sum -c --quiet $T/merged_run3.SHA1SUMS) >> $OUTD/logs/fetch.log 2>&1 \
    || { log "ABORT: sha1 check of the fetched merge failed"; exit 4; }
  mv $MERGED.fetch $MERGED
  log "trace merge fetched and sha1-checked ($(du -sh $MERGED | cut -f1); SHA1SUMS sha1 $(sha1sum < $T/merged_run3.SHA1SUMS | cut -c1-12))"
fi
ASHA=$(python3 -c "import json; print(json.load(open('$MERGED/MERGE.json'))['adapter_sha1'][:12])")

# ---- harness env (as dopt9b_measure_r3.sh)
export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh; export DOPT_CODE=$H PYTHONPATH=$H
HPY=$DOPT_PY
P=$OUTD/problems_drc.jsonl
mkprob() {   # problems of the shards in $SHF: the trace shards' rule (line index % 8 of the T4 T1 T3 T2 train files)
  for F in T4 T1 T3 T2; do cat $V4/$F/train.jsonl; done \
    | awk -v k=$K -v s="$(cat $SHF)" 'BEGIN{n=split(s, a, " "); for (j = 1; j <= n; j++) take[a[j]] = 1} take[(NR - 1) % k]' > $P
  N=$(wc -l < $P)
}
nfin() { $HPY -c "
import json, os, sys
d, n = sys.argv[1], 0
for l in open(sys.argv[2]):
    p = os.path.join(d, json.loads(l)['problem_id'] + '__s0.jsonl')
    try:
        with open(p, 'rb') as f:
            f.seek(max(0, os.path.getsize(p) - 65536)); last = f.read().decode(errors='replace').strip().splitlines()[-1]
        r = json.loads(last); n += r.get('type') == 'footer' and not r.get('failed')
    except Exception:
        pass
print(n)" $OUTD/episodes/$METHOD $P; }
relay() {
  rclone copy $OUTD gdrive:dopt_backup/$REL --exclude '*.partial' --exclude 'logs/vllm*' --contimeout 30s --timeout 300s \
    --retries 5 >> $OUTD/logs/relay.log 2>&1
}
N=0; [ -s $SHF ] && mkprob

if [ ! -s $SHF ] || [ $(nfin) -lt $N ]; then
  # ---- GPU 4
  log "waiting for $W/gpu4.lock (round-3 evaluation)"
  exec 9>"$W/gpu4.lock"
  flock 9; sleep 10; gpu_free
  log "holding $W/gpu4.lock"
  [ -s $SHF ] || { echo "$(date '+%F %T')" | rclone rcat gdrive:dopt_backup/$REL/DRC_READY --contimeout 30s --timeout 120s --retries 5 \
                   && log "DRC_READY written to gdrive:dopt_backup/$REL"; }
  PORT=$($HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  SP=""; trap '[ -n "$SP" ] && { kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null; }' EXIT
  for MS in ${MAX_SEQS:-96} 48; do
    ( unset PYTHONPATH LD_LIBRARY_PATH
      export VLLM_CACHE_ROOT=$W/cache/vllm CUDA_CACHE_PATH=$W/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
      export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor HF_HOME=$W/hf
      exec setsid $PYV -m vllm.entrypoints.openai.api_server --model $MERGED --served-model-name base \
        --host 127.0.0.1 --port $PORT --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 131072 \
        --gpu-memory-utilization 0.90 --max-num-seqs $MS --enable-prefix-caching \
        --limit-mm-per-prompt '{"image":0,"video":0}' ) > $OUTD/logs/vllm.log 2>&1 &
    SP=$!
    T0=$(date +%s); UP=0
    until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
      kill -0 $SP 2>/dev/null || break
      [ $(( $(date +%s) - T0 )) -lt 1800 ] || break
      sleep 10
    done
    curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { UP=1; break; }
    log "vLLM with max-num-seqs $MS did not come up ($(grep -iE 'error' $OUTD/logs/vllm.log | tail -2 | cut -c1-300))"
    kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null; sleep 10; gpu_free
    cp $OUTD/logs/vllm.log $OUTD/logs/vllm_fail_$MS.log
  done
  [ $UP = 1 ] || { log "ABORT: vLLM did not come up"; exit 7; }
  log "vLLM ready (max-num-seqs $MS, $(( $(date +%s) - T0 )) s; $(grep -E 'GPU KV cache size|Maximum concurrency' $OUTD/logs/vllm.log | tail -2 | sed 's/.*\] //' | tr '\n' ' '))"
  if [ ! -s $SHF ]; then
    waited=0
    until rclone copyto gdrive:dopt_backup/$REL/SHARDS $SHF.tmp --contimeout 30s --timeout 120s 2>/dev/null && [ -s $SHF.tmp ]; do
      [ $waited -ge 90 ] && { log "SHARDS not on Drive after $waited min: the base shards only"; echo "$BASE_SHARDS" > $SHF.tmp; break; }
      sleep 30; waited=$((waited + 1))
    done
    mv $SHF.tmp $SHF
  fi
  mkprob
  C=${CONC:-$(( (N + 1) / 2 ))}; [ $C -le $MS ] || C=$MS
  log "shards $(cat $SHF) = $N problems, $(nfin) finished; $C episodes at once"
  for TRY in 1 2 3; do
    $HPY -m dopt.cli llm --problems $P --base-url http://127.0.0.1:$PORT/v1 --model base \
      --tokenizer $MERGED --method $METHOD --actor-id "Qwen/Qwen3.5-9B@c2022362+run3@$ASHA(merged)" \
      --checkpoint "$MERGED (trace merge of run3/final sha1 $ASHA, merge_sft_adapter.py; fetched to drc)" --seeds 1 \
      --concurrency $C --think-budget 8000 --answer-cap 1024 --max-model-len 131072 \
      --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --no-token-ids --out $OUTD/episodes \
      >> $OUTD/logs/client.log 2>&1
    CRC=$?
    n=$(nfin)
    log "client try $TRY exit $CRC: $n of $N finished ($(grep -E 'Avg generation throughput' $OUTD/logs/vllm.log | tail -1 | sed 's/.*Avg generation throughput: //' | cut -c1-60))"
    [ $n -ge $N ] && break
  done
  kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null; SP=""
  exec 9>&-
  log "released $W/gpu4.lock"
fi
n=$(nfin)
relay && echo "$n of $N finished (shards $(cat $SHF)) $(date '+%F %T')" | rclone rcat gdrive:dopt_backup/$REL/DONE --contimeout 20s --timeout 120s \
  && log "episodes relayed to gdrive:dopt_backup/$REL ($n of $N finished; DONE written)" \
  || { log "ABORT: relay to Drive failed (logs/relay.log)"; exit 9; }
[ $n -ge $N ] || exit 8
