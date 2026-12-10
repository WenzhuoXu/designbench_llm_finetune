#!/bin/bash
#SBATCH -p preempt
#SBATCH -c 48
#SBATCH --mem=150G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -J vm_prover
#SBATCH -o /project/community/wxu2/dopt_b1_9b/vm_data/logs/prover_rev_%j.out
# Second chain on a prover shard (12-10 00:3x): rl T1 only, the shard's items in reverse order, output prover_<SH>r.jsonl.
# The forward chain (prover_run.sbatch) and this one each read every chain's output at link start, so they meet in the
# middle; prover_fit dedups by key. sbatch --export=ALL,SH=<i>,NSH=6 prover_rev.sbatch
R9=/project/community/wxu2/dopt_b1_9b
source /project/community/wxu2/dopt/solvers/env.sh
export PYTHONPATH=$R9/harness:$R9/impl_cap4:$R9/vm_prep PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=$R9/vm_data/prover
echo "[prover_rev] shard $SH/$NSH start $(date) $(hostname) cpus ${SLURM_CPUS_PER_TASK}"
$DOPT_PYTHON -m dopt_vm.prover --work $W/work.jsonl --out $W/run --shard $SH --nshards $NSH --families T1 --kinds rl \
  --reverse --tag r --workers ${SLURM_CPUS_PER_TASK:-48}
echo "[prover_rev] shard $SH end rc=$? $(date)"
