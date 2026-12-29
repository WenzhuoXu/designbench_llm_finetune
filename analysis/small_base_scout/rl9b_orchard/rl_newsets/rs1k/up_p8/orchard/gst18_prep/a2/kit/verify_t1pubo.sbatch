#!/bin/bash
#SBATCH -J verify_t1pubo
#SBATCH -p general
#SBATCH -N1 -n1 -c 32
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /project/community/wxu2/dopt_b1_9b/t1pubo_eval/state/verify_job.out
# The replay check of stage 98zz_w2opub_9b (lines of t1pubo_eval/state/LINES) as its episodes land, on CPUs of its own; per-episode results are kept.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; H=$R9/harness_t1opw; X=$R9/t1pubo; E=$R9/t1pubo_eval; T=/tmp/vt1pubo_$SLURM_JOB_ID; mkdir -p $T/agf; trap 'rm -rf $T' EXIT
export DOPT_CODE=$H; source $W/dopt/solvers/env.sh; source $W/dopt/solvers/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H DOPT_AGFEAS=$R9/lab27/t1opw/stack/agfeas AGF_TMP=$T/agf TMPDIR=$T OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
(cd $R9/lab27/t1opw && md5sum -c --quiet $X/STACK_t1opw.md5) && (cd $H && md5sum -c --quiet $X/HARNESS_T1OPW.md5) || { echo "ABORT: harness or stack fails its md5 list"; exit 3; }
declare -A N=([tlc17b]=tlc17b_qwen35_9b_g112 [fcr1g17]=fcr1_qwen35_9b_g17 [cs3]=cs3_qwen35_9b); A=()
for L in $(cat $E/state/LINES); do A+=("$L=$E/meas_$L/runs/sft/episodes_T1pub/${N[$L]}=$E/meas_$L/runs/sft/verify_T1pub.json=$E/state/verify_$L.done"); done
$DOPT_PY $X/verify_follow.py $R9/t1op_prep/heldout/T1pub_t1op.jsonl 84 $SLURM_CPUS_ON_NODE $E/state/verify_cache "${A[@]}"
[ $(ls $E/state/verify_*.done | wc -l) -eq $(wc -w < $E/state/LINES) ] && ~/bin/gbk.sh $E orchard/project/dopt_b1_9b/t1pubo_eval keep 2>&1 | tail -1
