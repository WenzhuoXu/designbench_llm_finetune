#!/bin/bash
# k4_score.sh : arm K4 scored (11-28): k4_table.py with both readers, k4_recount.py (second scorer). Reports in
# full_eval/arms/k4/.
set -uo pipefail
E=/storage/wxu/con1/full_eval; AT=/storage/wxu/con1/review_tmp/v1128D/attack; X=$E/arms/k4
K=$E/k4/preds_base_v3_dir_8k_k4_t08.jsonl; D=$E/base_think2/preds_base_v3_dir_8k.jsonl
export CON1_LIB=$E/lib_v9 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
PY=/opt/anaconda3/bin/python
Q=/storage/wxu/con1/arm/main/queries_v3_inv2cs.jsonl
mkdir -p $X
echo "K4 $K sha1 $(sha1sum < $K | cut -c1-12) lines $(wc -l < $K); arm D $D sha1 $(sha1sum < $D | cut -c1-12)" > $X/report.txt
for R in facets indep; do
  $PY $E/arms/k4_table.py --queries $Q --qflags $E/flags_v3_inv2cs.tsv --lflags $E/line_flags_v3_inv2cs.tsv \
    --comp $AT/comp_preds.pkl --comp-best $AT/comp_best.pkl --armd $D --k4 $K --reader $R --out $X/k4_$R.txt > /dev/null 2> $X/k4_$R.err
  echo "k4_table $R rc $?" >> $X/report.txt
done
$PY $E/arms/k4_recount.py $Q $E/inv2cs/flagged_any.tsv $E/line_flags_v3_inv2cs.tsv $D $K > $X/k4_recount.txt 2>&1
echo "k4_recount rc $?" >> $X/report.txt
echo "K4_SCORE_DONE $(date '+%F %T')" >> $X/report.txt
cat $X/report.txt
