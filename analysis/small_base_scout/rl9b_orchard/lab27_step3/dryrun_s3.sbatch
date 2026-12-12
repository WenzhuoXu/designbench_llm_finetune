#!/bin/bash
#SBATCH -J lab27s3_dry
#SBATCH -p preempt
#SBATCH --requeue
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 3:00:00
#SBATCH --exclude=orchard-community-4
#SBATCH -o /project/community/wxu2/dopt_b1_9b/lab27/step3/logs/dryrun_%j.out
# lab27 step 3 row counts for the coordinator (order 12-12 midday: counts before the stages are installed): round 3 scored
# on the units collected so far (Orchard run3 + drc C files pulled from Drive; lab27_score.py scores complete states only),
# then build_rows_s2.py on rounds 1-3 + rows_r3, as lab27s3_train.sh does. CPU only, off the chain node. Output in
# step3/work/dry (counts kept; the row files are removed after the counts). The stage itself scores round 3 again once the
# collection has ended.
set -o pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; S2=$L/step2; S3=$L/step3; B=$W/dopt/solvers; M9=$R9/merged_run3
O=$S3/work/dry; SRC=$S3/work/src; CH=$S3/work/cache/home
mkdir -p $O $SRC $CH $L/run3_drc/C
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') $(hostname) start"
rclone copy gdrive:dopt_backup/lab27/drc_run3/C $L/run3_drc/C --transfers 8 -q
[ "$(sha1sum < $SRC/rows_r3.jsonl 2>/dev/null | cut -c1-12)" = 5d176e3ce9b1 ] || \
  rclone copy gdrive:dopt_backup/drc/home/dopt_9b/rows_r3/rows_r3.jsonl $SRC/ --transfers 4 -q
[ "$(sha1sum < $SRC/rows_r3.jsonl | cut -c1-12)" = 5d176e3ce9b1 ] || { echo "rows_r3 sha1 mismatch"; exit 3; }
echo "$(date '+%F %T') C files: orchard $(ls $L/run3/C | wc -l), drc $(ls $L/run3_drc/C | wc -l)"
(cd $L && md5sum -c --quiet MD5SUMS_score) || { echo "MD5SUMS_score mismatch"; exit 2; }
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$R9/harness PYTHONPATH=$R9/harness:$L HOME=$CH
rm -rf $O/score_r3p
(cd $R9/harness && $DOPT_PY $L/lab27_score.py --states $L/states_lab27_r3.jsonl --pool $R9/pool_r3h_9b \
  --runs $L/run3,$L/run3_drc --tokenizer $M9 --out $O/score_r3p --workers 30) > $O/score.log 2>&1 \
  || { echo "score FAIL"; tail -20 $O/score.log; exit 1; }
echo "$(date '+%F %T') scored: $($DOPT_PY -I -c "import json; s=json.load(open('$O/score_r3p/summary.json')); print('states', s['states_complete'], 'rows', s['rows'])")"
rm -rf $O/rows
$DOPT_PY $S3/build_rows_s2.py --score $L/score_184828,$S2/work/score_r2,$O/score_r3p --rows-r3 $SRC/rows_r3.jsonl \
  --out $O/rows --tokenizer $M9 > $O/build.log 2>&1 || { echo "builder FAIL"; tail -30 $O/build.log; exit 1; }
cat $O/rows/report.md
NG=$(wc -l < $O/rows/rows_s2_g27.jsonl); NM=$(wc -l < $O/rows/rows_s2_mix.jsonl); N=$(wc -l < $O/rows/rows_s2.jsonl)
BYR=$(grep -o '"lab27_round": "r[0-9]"' $O/rows/rows_s2_g27.jsonl | sort | uniq -c | awk '{printf "%s %s; ", $3, $1}' | tr -d '"')
echo "COUNTS screened by round: ${BYR}screened $NG, mix-in $NM, total $N, steps $(( (N + 15) / 16 ))"
rm -f $O/rows/rows_s2.jsonl $O/rows/rows_s2_mix.jsonl
echo "$(date '+%F %T') DONE"
