#!/bin/bash
#SBATCH -p preempt
#SBATCH -N 1
#SBATCH -c 48
#SBATCH --mem=150G
#SBATCH -t 03:00:00
#SBATCH --requeue
#SBATCH -o /project/community/wxu2/dopt_b1_9b/cap5fv2/prover/companion_%j.log
# cap5fv2 (stage 68): impl_cap4v's companion with its log in the cap5fv2 run dir and impl_cap5fv2 as the default code. Serves
# every update directory <run>/prover/step<NNNNN> as it opens (START.json present, CLOSED absent): greedy prover units and
# cap5fv finisher units (fin#<family>#<sha>, dopt_vm/finisher.py), claiming a unit when one of its processes is free to run it;
# a preempted companion's heartbeat stops and the trainer node's tail server re-runs its claimed units. Submitted by
# dopt_vm/prover_hook.py (job name vm_prov_<run>, PROVER_ROOT exported); ends when <run>/DONE exists, no update opened for
# 3 h, or at its 3 h limit. CPU only, no GPU.
set -u
R9=/project/community/wxu2/dopt_b1_9b
IMPL=${DOPT_B1_9B_IMPL:-$R9/impl_cap5fv2}
source /project/community/wxu2/dopt/solvers/env.sh
export PYTHONPATH=${DOPT_B1_9B_HARNESS:-$R9/harness_cap5fv2}:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[companion] $(date +%FT%T) $(hostname) job ${SLURM_JOB_ID:-} root $PROVER_ROOT impl $IMPL"
exec "$DOPT_PYTHON" -m dopt_vm.prover --companion "$PROVER_ROOT" --workers ${SLURM_CPUS_PER_TASK:-48}
