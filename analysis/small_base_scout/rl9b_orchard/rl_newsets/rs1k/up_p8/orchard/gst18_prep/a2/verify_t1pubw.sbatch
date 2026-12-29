#!/bin/bash
#SBATCH -J verify_t1pubw
#SBATCH -N1 -n1 -c 32
#SBATCH --mem=96G
#SBATCH -t 08:00:00
#SBATCH --requeue
#SBATCH -o /project/community/wxu2/dopt_b1_9b/gst18_prep/a2/verify_t1pubw_%j.out
# The replay check of the running stage 98zz_w1pub_9b on CPUs of its own, last line of the stage first; the stage skips a line whose mark exists.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; H=$R9/harness_rs1; E=$R9/t1pubw_eval; V=$R9/gst18_prep/a2; T=/tmp/vt1pubw_$SLURM_JOB_ID; mkdir -p $T/agf; trap 'rm -rf $T' EXIT
export DOPT_CODE=$H; source $W/dopt/solvers/env.sh; source $W/dopt/solvers/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H DOPT_AGFEAS=$R9/lab27/t1w/stack/agfeas AGF_TMP=$T/agf TMPDIR=$T OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
(cd $R9/lab27/t1w && md5sum -c --quiet $R9/t1pubw/STACK_t1w.md5) || exit 3
a() { echo "$1=$E/meas_$1/runs/sft/episodes_T1pub/$2=$E/meas_$1/runs/sft/verify_T1pub.json=$E/state/verify_$1.done"; }
$DOPT_PY $V/verify_follow.py $R9/rs1_prep/heldout/T1pub.jsonl 84 $SLURM_CPUS_ON_NODE $V/cache_t1pubw $(a cs3 cs3_qwen35_9b) $(a fcr1g17 fcr1_qwen35_9b_g17) $(a tlc17b tlc17b_qwen35_9b_g112)
