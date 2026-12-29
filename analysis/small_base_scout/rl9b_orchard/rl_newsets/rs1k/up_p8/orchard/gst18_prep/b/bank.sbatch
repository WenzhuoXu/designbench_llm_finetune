#!/bin/bash
#SBATCH -J gst18_bank
#SBATCH -p general
#SBATCH -N1 -n1 -c 24
#SBATCH --mem=64G
#SBATCH -t 10:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /project/community/wxu2/dopt_b1_9b/gst18_prep/b/bank.out
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; H=$R9/harness_t1opw; X=$R9/gst18_prep/b; T=/tmp/bank_$SLURM_JOB_ID; mkdir -p $T/agf; trap 'rm -rf $T' EXIT
export DOPT_CODE=$H; source $W/dopt/solvers/env.sh; source $W/dopt/solvers/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H DOPT_AGFEAS=$R9/lab27/t1ope/stack/agfeas AGF_TMP=$T/agf TMPDIR=$T OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
(cd $R9/lab27/t1ope && md5sum -c --quiet $X/STACK_t1ope.md5) || exit 3
$DOPT_PY $X/bank.py $X/bank $SLURM_CPUS_ON_NODE
