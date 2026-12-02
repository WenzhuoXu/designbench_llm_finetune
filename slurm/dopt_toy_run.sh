#!/bin/bash
# Comparator run on the toy truss family (Orchard CPU job).
# Usage: sbatch -p preempt -A ccm --qos=preempt_qos -c 32 --mem=32G -t 6:00:00 slurm/dopt_toy_run.sh [RUN_NAME]
set -uo pipefail
ROOT=/project/community/wxu2/dopt
PY=$ROOT/envs/harness/bin/python
RUN=${1:-toy_run1}
OUT=$ROOT/data/harness/$RUN
W=${SLURM_CPUS_PER_TASK:-16}
cd $ROOT/repo/harness
mkdir -p $OUT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
$PY -c 'import matplotlib' 2>/dev/null || $ROOT/envs/harness/bin/pip install -q matplotlib
echo "=== $(date -Is) $(hostname) run $RUN workers $W"
[ -s $OUT/problems.jsonl ] || $PY -m dopt.cli make-problems --family toy_truss2d --n ${NPROB:-24} --out $OUT/problems.jsonl
$PY -m dopt.cli run --problems $OUT/problems.jsonl --methods uniform,greedy,phi_select,evo --seeds 3 --workers $W --out $OUT/episodes
$PY -m dopt.cli run --problems $OUT/problems.jsonl --methods cmaes,nsga2,turbo --seeds 3 --workers $W --out $OUT/episodes
$PY -m dopt.cli verify --episodes $OUT/episodes --out $OUT/verify.json
$PY -m dopt.cli score --episodes $OUT/episodes --out $OUT/summary.json --plot $OUT/s_curves.png
echo "=== $(date -Is) done"
