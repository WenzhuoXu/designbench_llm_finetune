#!/bin/bash
#SBATCH -p cpuonly
#SBATCH -c 24
#SBATCH --mem=72G
#SBATCH -t 04:00:00
#SBATCH -J vm_prover_t1b
#SBATCH -o /trace/group/biosimmlab/wxu2/prover_t1/prover_trace_b_%j.out
# Prover run, second block: 300 rl T1 units handed over from Orchard at 03:15 (trace_split.py into trace_t1b; claimed on
# Orchard). Runs after the first block (job 783971; the check unit matched Orchard exactly). Code and family_units from
# trace_t1 (same copy).
P=/trace/group/biosimmlab/wxu2/prover_t1
T=$P/trace_t1
TB=$P/trace_t1b
B=/trace/group/biosimmlab/wxu2/scratch_rescue_20261203/dopt/bundle/test_v1
cd $P
if [ ! -d $TB ]; then
  echo "179fc8f39c23b164d0b571ee81828e8f  in/trace_t1b.tgz" | md5sum -c - || exit 3
  tar xzf in/trace_t1b.tgz
fi
source $B/env.sh
export PYTHONPATH=$T/code/harness:$T/code/impl_cap4:$T/code/vm_prep PYTHONNOUSERSITE=1 DOPT_R9=$T
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $TB
echo "[prover_trace_b] start $(date) $(hostname) cpus ${SLURM_CPUS_PER_TASK}"
$DOPT_PYTHON -m dopt_vm.prover --work work_trace.jsonl --out run --shard 0 --nshards 1 --families T1 --kinds rl \
  --tag trace --workers 24
echo "[prover_trace_b] end rc=$? $(date)"
