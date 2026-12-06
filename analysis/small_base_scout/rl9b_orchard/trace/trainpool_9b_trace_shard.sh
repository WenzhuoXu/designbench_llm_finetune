#!/bin/bash
#SBATCH -p biosimmlab,batch
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH --gres=gpu:a40:1
#SBATCH -c 12
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH --array=0-7
#SBATCH -J dopt9b_tp_a40
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/runs/v4_train_sft9b/logs/shard_%A_%a.out
# 9B train-pool episodes on trace A40s (coordinator 12-06 04:00; the Orchard H100s are gone until the afternoon).
# The role and settings of trainpool_9b_orchard.sh, split over SHARDS array tasks: task i takes the problems with line
# index % SHARDS == i of the 200 v4 train problems (T4 T1 T3 T2 order, so every shard gets every family). One A40 and one
# TP1 vLLM 0.29.0 server (the kshot env's version) per task, serving the trace merge of run3/final ($S/b1/merged_run3);
# the dopt client + solvers on the task's CPUs with trace numerics (the environment build_pool.sh replays in).
# Settings: format v2, B 40, think 8,000 force-closed, answer cap 1,024, k_recent 3, T 1.0 / top-p .95 / top-k 20 /
# presence 1.5, max-model-len 131072, harness 55159df, method cs3_qwen35_9b_merged, seed 0; decisions checkpointed
# (a requeued task resumes). All tasks write $S/runs/v4_train_sft9b/episodes (disjoint problem sets).
# Partitions: biosimmlab (its QoS allows the account 1 GPU at a time) and batch (no GPU cap; jobs there can be requeued
# by higher-tier partitions, and a requeued task resumes from the decision checkpoints).
# vLLM 0.29.0+cu129 (trace A40 driver 545 = CUDA 12.3). Sampler: VLLM_USE_FLASHINFER_SAMPLER=0, vLLM's own top-k/top-p
# filter + sampling (FlashInfer's sampler JIT-compiles and needs nvcc + ninja); same distribution for the same settings.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
C=$S/code/b1_9b
H=$C/harness
PY=$S/envs/harness/bin/python
VPY=$S/envs/vllm/bin/python
V4=$S/data/families/v4
OUT=$S/runs/v4_train_sft9b
MERGED=$S/b1/merged_run3
K=${SHARDS:-8}
I=${SLURM_ARRAY_TASK_ID:-0}
FAMS="T4 T1 T3 T2"
mkdir -p $OUT/logs $OUT/state $OUT/episodes $OUT/shards $S/tmp
log() { echo "=== $(date '+%F %T') [shard $I/$K $(hostname)] $*" | tee -a $OUT/LOG.txt; }
export CONDA_PKGS_DIRS=$S/cache/conda_pkgs PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg HF_HOME=$S/hf/home
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
[ -s $MERGED/MERGE.json ] || { log "ABORT: $MERGED/MERGE.json missing"; exit 2; }
[ "$(cat $H/COMMIT 2>/dev/null)" = 55159df ] || { log "ABORT: $H is not commit 55159df"; exit 3; }
ASHA=$($PY -c "import json; print(json.load(open('$MERGED/MERGE.json'))['adapter_sha1'][:12])")
METHOD=cs3_qwen35_9b_merged

# ---- this shard's problems
P=$OUT/shards/problems_$I.jsonl
if [ ! -s $P ]; then
  for F in $FAMS; do cat $V4/$F/train.jsonl; done | awk -v k=$K -v i=$I '(NR - 1) % k == i' > $P.tmp && mv $P.tmp $P
fi
N=$(wc -l < $P)
nfin() { $PY -c "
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
print(n)" $OUT/episodes/$METHOD $P; }
[ $(nfin) -ge $N ] && { log "all $N problems of this shard finished"; exit 0; }

# ---- trace harness env (as build_pool.sh: its python, libs and DOPT_PYTHON) and one solver check per family on this node
export PYTHONPATH=$H LD_LIBRARY_PATH=$S/envs/harness/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} DOPT_PYTHON=$PY
$PY -c 'import skfem' 2>/dev/null || $S/envs/harness/bin/pip install -q scikit-fem==12.0.2
cd $H
for F in $FAMS; do
  $PY -m dopt.solver_check $V4/$F/train.jsonl --per source --n 1 --out $OUT/state/$F.check.$(hostname).json \
    > $OUT/logs/$F.check.$(hostname).log 2>&1 || { log "ABORT: $F solver check failed ($OUT/logs/$F.check.$(hostname).log)"; exit 2; }
done

# ---- vLLM server on this task's A40
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
VL=$OUT/logs/vllm_${SLURM_ARRAY_JOB_ID:-x}_$I.log
( unset PYTHONPATH LD_LIBRARY_PATH; export VLLM_CACHE_ROOT=$S/cache/vllm VLLM_NO_USAGE_STATS=1 HF_HOME=$S/hf/home
  export VLLM_USE_FLASHINFER_SAMPLER=0
  exec setsid $VPY -m vllm.entrypoints.openai.api_server --model $MERGED --served-model-name base \
    --host 127.0.0.1 --port $PORT --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 131072 \
    --gpu-memory-utilization 0.92 --max-num-seqs ${MAX_SEQS:-32} --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' ) > $VL 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $VL | tail -2 | cut -c1-300))"; exit 7; }
  [ $(( $(date +%s) - T0 )) -lt 2400 ] || { log "ABORT: vLLM not ready in 40 min"; exit 7; }
  sleep 10
done
log "vLLM ready ($(( $(date +%s) - T0 )) s; $(ls $S/envs/vllm/lib/python3.11/site-packages | grep -E '^(vllm|torch)-[0-9].*dist-info' | sed 's/.dist-info//' | tr '\n' ' '); $(grep -E 'GPU KV cache size|Maximum concurrency' $VL | tail -2 | sed 's/.*\] //' | tr '\n' ' ')); $N problems, $(nfin) finished"

# ---- episodes (up to 3 client tries; finished skipped, partial resumed, failed rerun)
for TRY in 1 2 3; do
  $PY -m dopt.cli llm --problems $P --base-url http://127.0.0.1:$PORT/v1 --model base \
    --tokenizer $MERGED --method $METHOD --actor-id "Qwen/Qwen3.5-9B@c2022362+run3@$ASHA(merged)" \
    --checkpoint "$MERGED (trace merge of run3/final sha1 $ASHA, merge_sft_adapter.py)" --seeds 1 --concurrency ${CONC:-$N} \
    --think-budget 8000 --answer-cap 1024 --max-model-len 131072 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --no-token-ids --out $OUT/episodes \
    >> $OUT/logs/client_$I.log 2>&1
  CRC=$?
  n=$(nfin)
  log "client try $TRY exit $CRC: $n of $N finished ($(grep -E 'Avg generation throughput' $VL | tail -1 | sed 's/.*Avg generation throughput: //' | cut -c1-60))"
  [ $n -ge $N ] && exit 0
done
log "unfinished: $n of $N"
exit 8
