#!/bin/bash
# unclear_score.sh : arm D-unclear scored (11-28): unclear_table.py with both readers, unclear_recount.py (second scorer),
# arm_split.py (11-28 layout, D8k vs D-unclear; 'unclear' lines count as not right there), reader_vs_attack and
# answer_form_counts. Reports in full_eval/arms/base_v3_dirunc_8k_sub300/.
set -uo pipefail
E=/storage/wxu/con1/full_eval; B=$E/base_think2; AT=/storage/wxu/con1/review_tmp/v1128D/attack; X=$E/arms/base_v3_dirunc_8k_sub300
export CON1_LIB=$E/lib_v9 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
PY=/opt/anaconda3/bin/python
Q=/storage/wxu/con1/arm/main/queries_v3_inv2cs.jsonl
U=$B/preds_base_v3_dirunc_8k_sub300.jsonl
mkdir -p $X
echo "D-unclear $U sha1 $(sha1sum < $U | cut -c1-12) lines $(wc -l < $U)" > $X/report.txt
for R in facets indep; do
  $PY $E/arms/unclear_table.py --queries $Q --qflags $E/flags_v3_inv2cs.tsv --lflags $E/line_flags_v3_inv2cs.tsv \
    --comp $AT/comp_preds.pkl --comp-best $AT/comp_best.pkl --ref $E/v3/preds_c2m_stage1_final_v3.jsonl,$E/v3/hf/preds_c2m_stage1_final_v3.jsonl \
    --unclear $U --armd $B/preds_base_v3_dir_8k.jsonl --armd-rep $B/preds_base_v3_dir_8k_rep.jsonl \
    --armd-rep $B/preds_base_v3_dir_8k_rep_drc.jsonl --reader $R --out $X/unclear_$R.txt > /dev/null 2> $X/unclear_$R.err
  echo "unclear_table $R rc $?" >> $X/report.txt
done
$PY $E/arms/unclear_recount.py $Q $E/inv2cs/flagged_any.tsv $E/line_flags_v3_inv2cs.tsv $U $B/preds_base_v3_dir_8k.jsonl \
  $B/preds_base_v3_dir_8k_rep.jsonl $B/preds_base_v3_dir_8k_rep_drc.jsonl > $X/unclear_recount.txt 2>&1
echo "unclear_recount rc $?" >> $X/report.txt
bash $E/arms/arm_split.sh $X/split_1128 "D8k=$B/preds_base_v3_dir_8k.jsonl:dir Dunc=$U:dirunc" $B/subset_300.tsv > /dev/null
$PY $E/arms/reader_vs_attack.py /storage/wxu/con1/arm/main/queries_v3_inv2cs.jsonl $U dirunc 3 > $X/reader_vs_attack.txt 2>&1
$PY $E/arms/answer_form_counts.py $B/preds_base_v3_dir_8k.jsonl $U > $X/answer_form_counts.txt 2>&1
echo "UNCLEAR_SCORE_DONE $(date '+%F %T')" >> $X/report.txt
cat $X/report.txt
