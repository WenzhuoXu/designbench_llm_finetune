#!/bin/bash
#SBATCH -p preempt
#SBATCH -A ccm
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -J k5_readout
#SBATCH -o /project/community/wxu2/kshot5/logs/readout_%j.log
# kshot5's frozen extra readouts (coordinator 12-02): sbatch readout_job.sh [PREDS] [OUTDIR]
# With the default PREDS it runs only once the kshot5 measurement has written its score report.
# Installed as /project/community/wxu2/kshot5/readout_job.sh; queued 12-02 with --dependency=afterany:179381:179389.
W=/project/community/wxu2
PREDS=${1:-$W/kshot5/eval_k5/preds_sib.jsonl}; OUT=${2:-$W/kshot5/readout}
if [ -z "${1:-}" ] && [ ! -s $W/kshot5/eval_k5/score_report.txt ]; then
  echo "$(date '+%F %T') kshot5 readout: no score report in $W/kshot5/eval_k5 yet: nothing run"; exit 3
fi
mkdir -p $OUT; cd $OUT
OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 $W/envs/kshot/bin/python \
  $W/repo_kshot5/scripts/con1/kshot5_readout.py --preds $PREDS --out $OUT > $OUT/readout_log.txt 2>&1
echo "rc $? $(tail -1 $OUT/readout_log.txt)"
