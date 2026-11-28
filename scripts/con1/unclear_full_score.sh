#!/bin/bash
# unclear_full_score.sh : arm D-unclear-full scored (11-28): unclear_table.py on all 5,087 questions (both readers; no
# arm-D repeats exist off the subset), unclear_recount.py (second scorer), the 11-28 layout (arm_split.sh, D8k vs
# D-unclear-full, lib_v9 reader), and on subset_300 the agreement of the full run with the two 300-question runs
# (unclear_rep.py, a third run of the same questions). Reports in full_eval/arms/base_v3_dirunc_8k_full/.
set -uo pipefail
E=/storage/wxu/con1/full_eval; B=$E/base_think2; AT=/storage/wxu/con1/review_tmp/v1128D/attack
X=$E/arms/base_v3_dirunc_8k_full
export CON1_LIB=$E/lib_v9 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
PY=/opt/anaconda3/bin/python
Q=/storage/wxu/con1/arm/main/queries_v3_inv2cs.jsonl
U=$E/uncfull/preds_base_v3_dirunc_8k.jsonl
S1=$E/v3/preds_c2m_stage1_final_v3.jsonl,$E/v3/hf/preds_c2m_stage1_final_v3.jsonl
mkdir -p $X
echo "D-unclear-full $U sha1 $(sha1sum < $U | cut -c1-12) lines $(wc -l < $U)" > $X/report.txt
for R in facets indep; do
  $PY $E/arms/unclear_table.py --queries $Q --qflags $E/flags_v3_inv2cs.tsv --lflags $E/line_flags_v3_inv2cs.tsv \
    --comp $AT/comp_preds.pkl --comp-best $AT/comp_best.pkl --ref $S1 --unclear $U --armd $B/preds_base_v3_dir_8k.jsonl \
    --reader $R --out $X/table_$R.txt > /dev/null 2> $X/table_$R.err
  echo "unclear_table $R rc $?" >> $X/report.txt
  for RUN in preds_base_v3_dirunc_8k_sub300 preds_base_v3_dirunc_8k_sub300_rep; do
    $PY $E/arms/unclear_rep.py --queries $Q --qflags $E/flags_v3_inv2cs.tsv --lflags $E/line_flags_v3_inv2cs.tsv \
      --run1 $B/$RUN.jsonl --run2 $U --armd $B/preds_base_v3_dir_8k.jsonl --reader $R --out $X/rep_vs_${RUN}_$R.txt > /dev/null 2>> $X/rep.err
    echo "unclear_rep $RUN $R rc $?" >> $X/report.txt
  done
done
$PY $E/arms/unclear_recount.py $Q $E/inv2cs/flagged_any.tsv $E/line_flags_v3_inv2cs.tsv $U $B/preds_base_v3_dir_8k.jsonl - - > $X/recount.txt 2>&1
echo "unclear_recount rc $?" >> $X/report.txt
CON1_LIB=$E/lib_v9 bash $E/arms/arm_split.sh $X/split_1128 "D8k=$B/preds_base_v3_dir_8k.jsonl:dir Dunc=$U:dirunc" - > /dev/null
echo "arm_split done" >> $X/report.txt
echo "UNCLEAR_FULL_SCORE_DONE $(date '+%F %T')" >> $X/report.txt
cat $X/report.txt
