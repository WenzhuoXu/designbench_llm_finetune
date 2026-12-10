#!/bin/bash
#SBATCH -J lab27_score
#SBATCH -p preempt
#SBATCH --requeue
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH -o /project/community/wxu2/dopt_b1_9b/lab27/logs/score_%j.out
# lab27 step 1, point 3-4: score every continuation (Orchard run + drc run via Drive), write the per-family table, the
# per-reply files and the row file. CPU only. Submitted with afterany on the collection jobs.
set -o pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; H=$R9/harness; B=$W/dopt/solvers; M9=$R9/merged_run3
export DOPT_CODE=$H; source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$L HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $L && md5sum -c --quiet MD5SUMS_score || { echo "MD5SUMS_score mismatch"; exit 3; }
cd $H
mkdir -p $L/run_drc/C $L/run_drc/done
rclone copy gdrive:dopt_backup/lab27/drc_run/C $L/run_drc/C --transfers 8 -q
O=$L/score_${SLURM_JOB_ID}
mkdir -p $O
echo "$(date '+%F %T') scoring: orchard C=$(ls $L/run/C | wc -l) drc C=$(ls $L/run_drc/C | wc -l)"
$DOPT_PY $L/lab27_score.py --states $L/states_lab27.jsonl --pool $R9/pool_r3h_9b --runs $L/run,$L/run_drc \
  --tokenizer $M9 --out $O --workers 30 > $O/score.log 2>&1 || { echo "score FAIL"; tail -30 $O/score.log; exit 1; }
for f in rows_g27_win replies_g27 replies_cs3 continuations; do gzip -kf $O/$f.jsonl; done
md5sum $O/*.gz $O/summary.* $O/states_scored.jsonl > $O/MD5SUMS
mkdir -p $HOME/lab27/score_${SLURM_JOB_ID}
cp $O/summary.md $O/summary.json $O/states_scored.jsonl $O/rows_g27_win.jsonl.gz $O/MD5SUMS $HOME/lab27/score_${SLURM_JOB_ID}/
~/bin/gbk.sh $O lab27/score_${SLURM_JOB_ID} keep
echo "$(date '+%F %T') DONE $O"
