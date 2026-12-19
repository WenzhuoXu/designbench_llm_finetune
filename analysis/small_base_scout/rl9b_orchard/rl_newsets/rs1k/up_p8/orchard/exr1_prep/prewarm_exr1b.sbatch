#!/bin/bash
#SBATCH --job-name=exr1b_prewarm
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/project/community/wxu2/dopt_b1_9b/exr1_prep/logs/prewarm_b_%j.out
# exr1b point 2: uncapped fin_t2cd on the fixed T2pub start incumbents into exr1/t2cd_cache_b (CPU only; a preempted
# run is resubmitted and skips what the cache holds).
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/exr1_prep; IMPL=$R9/impl_exr1b; H=$R9/harness_rs1; B=$W/dopt/solvers
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1 DOPT_T2CD_CACHE=$R9/exr1/t2cd_cache_b DOPT_T2CD_BOUND=700
mkdir -p $DOPT_T2CD_CACHE
echo "=== $(date '+%F %T') exr1b prewarm on $(hostname -s) job $SLURM_JOB_ID"
${DOPT_PYTHON:-$DOPT_PY} $X/t2cd_prewarm_pool.py $R9/pool_exr1 $X/t2cd_prewarm_b.json 46
echo "=== $(date '+%F %T') rc=$?"
