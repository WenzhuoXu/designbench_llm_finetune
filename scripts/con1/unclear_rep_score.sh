#!/bin/bash
# unclear_rep_score.sh : arm D-unclear-rep scored (11-28): agreement of the two D-unclear runs (unclear_rep.py, both
# readers), the repeat's own table (unclear_table.py, both readers), the second scorer on the repeat with the run-to-run
# agreement (unclear_recount.py). Reports in full_eval/arms/base_v3_dirunc_8k_sub300_rep/.
set -uo pipefail
E=/storage/wxu/con1/full_eval; B=$E/base_think2; AT=/storage/wxu/con1/review_tmp/v1128D/attack
X=$E/arms/base_v3_dirunc_8k_sub300_rep
export CON1_LIB=$E/lib_v9 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
PY=/opt/anaconda3/bin/python
Q=/storage/wxu/con1/arm/main/queries_v3_inv2cs.jsonl
U1=$B/preds_base_v3_dirunc_8k_sub300.jsonl; U2=$B/preds_base_v3_dirunc_8k_sub300_rep.jsonl
mkdir -p $X
echo "run1 $U1 sha1 $(sha1sum < $U1 | cut -c1-12); run2 $U2 sha1 $(sha1sum < $U2 | cut -c1-12) lines $(wc -l < $U2)" > $X/report.txt
for R in facets indep; do
  $PY $E/arms/unclear_rep.py --queries $Q --qflags $E/flags_v3_inv2cs.tsv --lflags $E/line_flags_v3_inv2cs.tsv \
    --run1 $U1 --run2 $U2 --armd $B/preds_base_v3_dir_8k.jsonl --reader $R --out $X/rep_$R.txt > /dev/null 2> $X/rep_$R.err
  echo "unclear_rep $R rc $?" >> $X/report.txt
  $PY $E/arms/unclear_table.py --queries $Q --qflags $E/flags_v3_inv2cs.tsv --lflags $E/line_flags_v3_inv2cs.tsv \
    --comp $AT/comp_preds.pkl --comp-best $AT/comp_best.pkl --ref $E/v3/preds_c2m_stage1_final_v3.jsonl,$E/v3/hf/preds_c2m_stage1_final_v3.jsonl \
    --unclear $U2 --armd $B/preds_base_v3_dir_8k.jsonl --armd-rep $B/preds_base_v3_dir_8k_rep.jsonl \
    --armd-rep $B/preds_base_v3_dir_8k_rep_drc.jsonl --reader $R --out $X/table_$R.txt > /dev/null 2> $X/table_$R.err
  echo "unclear_table $R rc $?" >> $X/report.txt
done
$PY $E/arms/unclear_recount.py $Q $E/inv2cs/flagged_any.tsv $E/line_flags_v3_inv2cs.tsv $U2 $B/preds_base_v3_dir_8k.jsonl \
  $B/preds_base_v3_dir_8k_rep.jsonl $B/preds_base_v3_dir_8k_rep_drc.jsonl $U1 > $X/recount.txt 2>&1
echo "unclear_recount rc $?" >> $X/report.txt
$PY $E/arms/answer_form_counts.py $U1 $U2 > $X/answer_form_counts.txt 2>&1
echo "UNCLEAR_REP_SCORE_DONE $(date '+%F %T')" >> $X/report.txt
cat $X/report.txt
