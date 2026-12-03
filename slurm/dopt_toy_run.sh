#!/bin/bash
# Comparator run on the toy truss family. CPU work runs on trace (spec_v1 §9).
# Usage (trace): sbatch -p cpuonly --qos=normal -A biosimmlab -c 32 --mem=48G -t 8:00:00 slurm/dopt_toy_run.sh [RUN_NAME]
# Resumable: finished episodes are skipped; failed ones are rerun.
set -uo pipefail
ROOT=/trace/home/wxu2/dopt
S=/trace/scratch/biosimmlab/wxu2/dopt           # home quota is tight: the env lives on scratch
ENV=$S/envs/harness
PY=$ENV/bin/python
RUN=${1:-toy_run1}
OUT=$S/runs/harness/$RUN                # scratch runs/ (copied off by the coordinator)
W=${SLURM_CPUS_PER_TASK:-16}
export MAMBA_ROOT_PREFIX=$S/mamba CONDA_PKGS_DIRS=$S/cache/conda_pkgs PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
echo "=== $(date -Is) $(hostname) run $RUN workers $W"
if ! $PY -c 'import numpy, scipy, openai, cma, pymoo, torch, botorch, gpytorch, matplotlib' 2>/dev/null; then
    [ -x $PY ] || $ROOT/envs/bin/micromamba create -y -q -p $ENV -c conda-forge python=3.11 numpy scipy pip
    ln -sfn $ENV $ROOT/envs/harness
    $ENV/bin/pip install -q --upgrade pip
    $ENV/bin/pip install -q numpy scipy openai cma pymoo matplotlib
    $ENV/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
    $ENV/bin/pip install -q botorch gpytorch
    $ENV/bin/pip freeze > $ROOT/envs/harness.freeze.txt
fi
$PY -c 'import sys, numpy, cma, pymoo, torch, botorch; print("env", sys.version.split()[0], numpy.__version__, cma.__version__, torch.__version__, botorch.__version__)' || exit 3
cd $ROOT/repo/harness
mkdir -p $OUT
[ -s $OUT/problems.jsonl ] || $PY -m dopt.cli make-problems --family toy_truss2d --n ${NPROB:-24} --out $OUT/problems.jsonl
$PY -m dopt.cli run --problems $OUT/problems.jsonl --methods uniform,greedy,phi_select,evo --seeds 3 --workers $W --out $OUT/episodes
$PY -m dopt.cli run --problems $OUT/problems.jsonl --methods cmaes,nsga2,turbo --seeds 3 --workers $W --out $OUT/episodes
$PY -m dopt.cli verify --episodes $OUT/episodes --problems $OUT/problems.jsonl --out $OUT/verify.json
$PY -m dopt.cli score --episodes $OUT/episodes --out $OUT/summary.json --plot $OUT/s_curves.png
echo "=== $(date -Is) done"
