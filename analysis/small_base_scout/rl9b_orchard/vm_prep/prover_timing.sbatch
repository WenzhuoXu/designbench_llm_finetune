#!/bin/bash
#SBATCH -p preempt
#SBATCH -c 64
#SBATCH --mem=200G
#SBATCH -t 01:00:00
#SBATCH -J vm_prover_t
#SBATCH -o /project/community/wxu2/dopt_b1_9b/vm_data/logs/prover_timing_%j.out
# Prover runner (P7 prover continuation, owner approved 12-09 17:2x): work list + per-family timing (32 logs each).
R9=/project/community/wxu2/dopt_b1_9b
source /project/community/wxu2/dopt/solvers/env.sh
export PYTHONPATH=$R9/harness:$R9/impl_cap4:$R9/vm_prep PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=$R9/vm_data/prover
mkdir -p $W
echo "[prover_t] start $(date) $(hostname)"
[ -f $W/work.jsonl ] || $DOPT_PYTHON -m dopt_vm.prover --build-work $W/work.jsonl || exit 1
for F in T3 T4 T2 T1; do
  s=$(date +%s)
  $DOPT_PYTHON -m dopt_vm.prover --work $W/work.jsonl --out $W/timing_$F --families $F --limit 32 --workers 32
  echo "[prover_t] $F $(( $(date +%s) - s )) s"
done
echo "[prover_t] end $(date)"
