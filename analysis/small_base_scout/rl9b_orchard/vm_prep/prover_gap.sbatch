#!/bin/bash
#SBATCH -p preempt
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -J vm_prover
#SBATCH -o /project/community/wxu2/dopt_b1_9b/vm_data/logs/prover_gap_%j.out
# Gap filler for the prover run (12-10 01:4x): all remaining rl T1 units (one shard of one), forward order, output
# prover_0g<jobid>.jsonl. Units are claimed per unit (run/claims), so any number of these jobs and the shard chains run side by
# side without running a unit twice. Small (-c 16 or 24 on the command line) to fit CPU gaps the 48-CPU links cannot.
R9=/project/community/wxu2/dopt_b1_9b
source /project/community/wxu2/dopt/solvers/env.sh
export PYTHONPATH=$R9/harness:$R9/impl_cap4:$R9/vm_prep PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=$R9/vm_data/prover
echo "[prover_gap] start $(date) $(hostname) cpus ${SLURM_CPUS_PER_TASK}"
$DOPT_PYTHON -m dopt_vm.prover --work $W/work.jsonl --out $W/run --shard 0 --nshards 1 --families T1 --kinds rl \
  --tag g${SLURM_JOB_ID} --workers ${SLURM_CPUS_PER_TASK:-16}
echo "[prover_gap] end rc=$? $(date)"
