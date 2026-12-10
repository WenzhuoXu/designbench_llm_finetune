#!/bin/bash
#SBATCH -p cpuonly
#SBATCH -c 24
#SBATCH --mem=72G
#SBATCH -t 06:00:00
#SBATCH -J vm_prover_t1
#SBATCH -o /trace/group/biosimmlab/wxu2/prover_t1/prover_trace_%j.out
# Prover run, 900 rl T1 units handed over from Orchard (12-10 02:4x; tools/trace_split.py; claimed on Orchard so its jobs skip
# them). Same bundle as Orchard (built on trace02; python md5 3d741fb2, ngspice-44.2), same code (harness, impl_cap4,
# vm_prep/dopt_vm copied from Orchard). One worker runs the check unit (done on Orchard; result compared exactly), 23 the block.
P=/trace/group/biosimmlab/wxu2/prover_t1
T=$P/trace_t1
B=/trace/group/biosimmlab/wxu2/scratch_rescue_20261203/dopt/bundle/test_v1
cd $P
if [ ! -d $T ]; then
  echo "97eecfc02acdafd53c42d52c463a97e3  in/trace_t1.tgz" | md5sum -c - || exit 3
  tar xzf in/trace_t1.tgz
fi
source $B/env.sh
export PYTHONPATH=$T/code/harness:$T/code/impl_cap4:$T/code/vm_prep PYTHONNOUSERSITE=1 DOPT_R9=$T
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $T
echo "[prover_trace] start $(date) $(hostname) cpus ${SLURM_CPUS_PER_TASK}"
$DOPT_PYTHON -m dopt_vm.prover --work work_check.jsonl --out run_check --shard 0 --nshards 1 --families T1 --kinds rl \
  --workers 1 > $P/check.log 2>&1 &
$DOPT_PYTHON -m dopt_vm.prover --work work_trace.jsonl --out run --shard 0 --nshards 1 --families T1 --kinds rl \
  --tag trace --workers 23
echo "[prover_trace] block rc=$? $(date)"
wait
echo "[prover_trace] end $(date)"
