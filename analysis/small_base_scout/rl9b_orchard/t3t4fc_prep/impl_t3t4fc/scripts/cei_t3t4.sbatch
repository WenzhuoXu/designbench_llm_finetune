#!/bin/bash
#SBATCH -p general
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -J t3t4fc_cei
#SBATCH -o /project/community/wxu2/dopt_b1_9b/t3t4fc/cei_%j.log
# t3t4fc item 4 (coordinator 12-12): class-entry index over the stored 9B train-problem logs, T3 and T4
# (dopt_vm/class_entry_index.py). CPU only; reads pool_r3h_9b, hzn1/hzn2 run/A,B and <stage>/rollouts_gpg; writes only
# under $R9/t3t4fc/cei_<job>. Solver calls: the replay verification of the 100 T3/T4 cs3 pool episodes only.
set -u
R9=/project/community/wxu2/dopt_b1_9b
IMPL=$R9/impl_t3t4fc
source /project/community/wxu2/dopt/solvers/env.sh
export PYTHONPATH=$R9/harness_cap5fv:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$R9/t3t4fc/cei_${SLURM_JOB_ID}
echo "[cei] $(date +%FT%T) $(hostname) job ${SLURM_JOB_ID} impl $IMPL out $OUT"
cd $IMPL && md5sum -c --quiet MD5SUMS && echo "[cei] impl md5 ok"
"$DOPT_PYTHON" -u -m dopt_vm.class_entry_index --r9 $R9 --out $OUT --workers ${SLURM_CPUS_PER_TASK:-32}
echo "[cei] $(date +%FT%T) exit $?"
