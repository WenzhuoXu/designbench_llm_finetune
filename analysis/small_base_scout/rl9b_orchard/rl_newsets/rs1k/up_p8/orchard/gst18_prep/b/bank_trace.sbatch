#!/bin/bash
#SBATCH -J gst18_bank
#SBATCH -p cpuonly-debug
#SBATCH --qos=normal
#SBATCH -N1 -n1 -c 24
#SBATCH -t 04:00:00
#SBATCH --open-mode=append
#SBATCH -o /trace/home/wxu2/dopt/gst18/bank.out
set -uo pipefail
N=$HOME/dopt/gst18; H=$N/harness_t1opw; T=${TMPDIR:-/tmp}/bank_$SLURM_JOB_ID; mkdir -p $T/agf; trap 'rm -rf $T' EXIT
export GST18_ROOT=$N DOPT_CODE=$H PYTHONPATH=$H DOPT_AGFEAS=$N/lab27/t1ope/stack/agfeas AGF_TMP=$T/agf TMPDIR=$T OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" OPENBLAS_CORETYPE=ZEN
PY=$HOME/dopt/envs/dopt/bin/python
echo "== $(date '+%F %T') job $SLURM_JOB_ID on $(hostname -s), $SLURM_CPUS_PER_TASK CPUs"
[ -e $N/D0_OK ] || { $PY $N/in/d0_check.py $SLURM_CPUS_PER_TASK && touch $N/D0_OK || { echo "design-0 readings differ: stop"; exit 4; }; }
$PY $N/gst18_prep/b/bank.py $N/gst18_prep/b/bank $SLURM_CPUS_PER_TASK
