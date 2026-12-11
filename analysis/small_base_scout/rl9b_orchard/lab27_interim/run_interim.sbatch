#!/bin/bash
#SBATCH -J lab27_interim
#SBATCH -p general
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 4:00:00
#SBATCH --exclude=orchard-community-4
#SBATCH -o /project/community/wxu2/dopt_b1_9b/lab27/score_interim_1211_1420/job_%j.out
# lab27 interim score (coordinator 12-11 14:20): lab27_score.py as it is (MD5SUMS_score checked) on the C files present
# now (Orchard run + run_drc as last synced), output only into this folder; read-only on lab27/run and run_drc;
# no bytecode written anywhere; no Drive or $HOME copy. CPU only, off the collection's node.
set -o pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; H=$R9/harness; B=$W/dopt/solvers; M9=$R9/merged_run3
O=$L/score_interim_1211_1420
export DOPT_CODE=$H; source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$L HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd $L && md5sum -c --quiet MD5SUMS_score || { echo "MD5SUMS_score mismatch"; exit 3; }
T0=$(date +%s)
echo "T0 $T0 $(date '+%F %T') $(hostname) orchard C=$(ls $L/run/C | wc -l) drc C=$(ls $L/run_drc/C | wc -l) done=$(ls $L/run/done | wc -l)"
cd $H
$DOPT_PY $L/lab27_score.py --states $L/states_lab27.jsonl --pool $R9/pool_r3h_9b --runs $L/run,$L/run_drc \
  --tokenizer $M9 --out $O/score --workers 30 > $O/score.log 2>&1 || { echo "score FAIL"; tail -30 $O/score.log; exit 1; }
echo "$(date '+%F %T') scored"
$DOPT_PY $O/interim_report.py --lab $L --score $O/score --t0 $T0 > $O/interim.md 2>&1 || { echo "report FAIL"; tail -30 $O/interim.md; exit 1; }
cat $O/interim.md
echo "$(date '+%F %T') DONE"
