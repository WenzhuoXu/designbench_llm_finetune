#!/bin/bash
#SBATCH -p preempt
#SBATCH -c 48
#SBATCH --mem=150G
#SBATCH -t 03:00:00
#SBATCH --requeue
#SBATCH -J vm_prover
#SBATCH -o /project/community/wxu2/dopt_b1_9b/vm_data/logs/prover_run_%j.out
# Prover runner over the ext_v4 sibling logs (P7 prover continuation, owner approved 12-09 17:2x; coordinator item 3).
# One shard per job: sbatch --export=ALL,SH=<i>,NSH=<n> prover_run.sbatch. Restart-safe (logged keys skipped), so a
# preempted / requeued / time-limited job resumes where it stopped. Order inside a shard: hzn, then rl T3, T4, T2, T1,
# groups in hashed order (any prefix of the output is a random subset of groups of that family).
R9=/project/community/wxu2/dopt_b1_9b
source /project/community/wxu2/dopt/solvers/env.sh
export PYTHONPATH=$R9/harness:$R9/impl_cap4:$R9/vm_prep PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=$R9/vm_data/prover
echo "[prover_run] shard $SH/$NSH start $(date) $(hostname) cpus ${SLURM_CPUS_PER_TASK}"
$DOPT_PYTHON -m dopt_vm.prover --work $W/work.jsonl --out $W/run --shard $SH --nshards $NSH --workers ${SLURM_CPUS_PER_TASK:-48}
echo "[prover_run] shard $SH end rc=$? $(date)"
