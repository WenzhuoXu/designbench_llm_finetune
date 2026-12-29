#!/bin/bash
#SBATCH -J post_d1tr
#SBATCH -p general
#SBATCH -N1 -n1 -c 32
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
# Replay check of every training-circuit episode of eval_tr.sh (D1TR_EVD), then the Drive copy.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; H=$R9/harness_rs1; E=$D1TR_EVD; T=/tmp/post_d1tr_$SLURM_JOB_ID; mkdir -p $T/agf; trap 'rm -rf $T' EXIT
export DOPT_CODE=$H; source $W/dopt/solvers/env.sh; source $W/dopt/solvers/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H DOPT_AGFEAS=$R9/lab27/t1w/stack/agfeas AGF_TMP=$T/agf TMPDIR=$T OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
rc=0
for m in meas meas_start; do
  V=$E/$m/runs/sft/verify_T1pub.json; [ -s $V ] && continue
  $DOPT_PY -m dopt.cli verify --episodes $E/$m/runs/sft/episodes_T1pub --problems $R9/d1tr_ek/T1pub_train.jsonl --workers $SLURM_CPUS_ON_NODE --out $V.tmp > $E/logs/verify_$m.log 2>&1 && mv $V.tmp $V || rc=1
  echo "$(date '+%F %T') [post d1tr] $m replay: $(head -c 160 $V 2>/dev/null | tr -d '\n')" | tee -a $E/POST_LOG.txt
done
~/bin/gbk.sh $E orchard/project/dopt_b1_9b/d1tr_eval keep 2>&1 | tail -1
exit $rc
