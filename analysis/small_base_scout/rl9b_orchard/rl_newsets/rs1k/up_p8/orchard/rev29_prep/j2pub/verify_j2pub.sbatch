#!/bin/bash
#SBATCH -J verify_j2pub
#SBATCH -p general
#SBATCH -N1 -n1 -c 32
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /project/community/wxu2/dopt_b1_9b/j2pub_eval/state/verify_job.out
# The replay check of stage 98zz_zj2pub_9b (lines of j2pub_eval/state/LINES) as its episodes land, on CPUs of its own; per-episode results are kept.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; H=$R9/harness_rs1; X=$R9/j2pub; E=$R9/j2pub_eval; T=/tmp/vj2pub_$SLURM_JOB_ID; mkdir -p $T/agf; trap 'rm -rf $T' EXIT
export DOPT_CODE=$H; source $W/dopt/solvers/env.sh; source $W/dopt/solvers/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H DOPT_AGFEAS=$R9/lab27/t1w/stack/agfeas AGF_TMP=$T/agf TMPDIR=$T OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
(cd $R9/lab27/t1w && md5sum -c --quiet $X/STACK_t1w.md5) || { echo "ABORT: harness or stack fails its md5 list"; exit 3; }
declare -A N=([lab27s8]=lab27s8_qwen35_9b [rs1k2]=rs1k2_qwen35_9b_g17); A=()
for L in $(cat $E/state/LINES); do A+=("$L=$E/meas_$L/runs/sft/episodes_T1pub/${N[$L]}=$E/meas_$L/runs/sft/verify_T1pub.json=$E/state/verify_$L.done"); done
$DOPT_PY $X/verify_follow.py $R9/rs1_prep/heldout/T1pub.jsonl 84 $SLURM_CPUS_ON_NODE $E/state/verify_cache "${A[@]}"
[ $(ls $E/state/verify_*.done | wc -l) -eq $(wc -w < $E/state/LINES) ] && ~/bin/gbk.sh $E orchard/project/dopt_b1_9b/j2pub_eval keep 2>&1 | tail -1
