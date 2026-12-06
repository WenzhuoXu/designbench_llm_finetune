#!/bin/bash
# Infra check before the A40 train-pool shards: the 55159df harness solves each family's train records exactly on a
# trace compute node, in the shard environment (trainpool_9b_trace_shard.sh).
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
C=$S/code/b1_9b
H=$C/harness
PY=$S/envs/harness/bin/python
V4=$S/data/families/v4
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HOME=$S/hf/home
export PYTHONPATH=$H LD_LIBRARY_PATH=$S/envs/harness/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} DOPT_PYTHON=$PY
$PY -c 'import skfem' 2>/dev/null || $S/envs/harness/bin/pip install -q scikit-fem==12.0.2
cd $H
mkdir -p $S/tmp/precheck
for F in T4 T1 T3 T2; do
  t0=$(date +%s)
  $PY -m dopt.solver_check $V4/$F/train.jsonl --per source --n 1 --out $S/tmp/precheck/$F.json > $S/tmp/precheck/$F.log 2>&1
  echo "$F rc=$? $(( $(date +%s) - t0 )) s: $(tail -2 $S/tmp/precheck/$F.log | tr '\n' ' ' | cut -c1-300)"
done
