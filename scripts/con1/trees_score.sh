#!/bin/bash
# trees_score.sh : the TREES comparator scored (11-28): trees_table.py with read-out dir_marg (primary) and dir (the
# joint argmax, second row), each with both readers; trees_recount.py (second scorer) for both read-outs.
# TREES_all = trees/t1128/preds_trees_all_*.jsonl; TREES_obs = trees/t1128/preds_trees_obs_*.jsonl (concatenated).
set -uo pipefail
E=/storage/wxu/con1/full_eval; B=$E/base_think2; AT=/storage/wxu/con1/review_tmp/v1128D/attack; T=$E/trees/t1128
X=$E/arms/trees
export CON1_LIB=$E/lib_v9 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
PY=/opt/anaconda3/bin/python
Q=/storage/wxu/con1/arm/main/queries_v3_inv2cs.jsonl
mkdir -p $X
cat $T/preds_trees_obs_*.jsonl > $X/preds_trees_obs_all_families.jsonl
S1=$E/v3/preds_c2m_stage1_final_v3.jsonl,$E/v3/hf/preds_c2m_stage1_final_v3.jsonl
{ echo "TREES_all: $(cat $T/preds_trees_all_*.jsonl | wc -l) lines, sha1 of the concatenation $(cat $T/preds_trees_all_*.jsonl | sha1sum | cut -c1-12)"
  echo "TREES_obs: $(wc -l < $X/preds_trees_obs_all_families.jsonl) lines, sha1 $(sha1sum < $X/preds_trees_obs_all_families.jsonl | cut -c1-12)"
  grep -h "states,.*transitions" $T/logs/trees_*_*.log 2>/dev/null || grep -h "states,.*transitions" $T/trees_*_*.log 2>/dev/null; } > $X/report.txt
for K in dir_marg dir; do
  for R in facets indep; do
    $PY $E/arms/trees_table.py --queries $Q --qflags $E/flags_v3_inv2cs.tsv --lflags $E/line_flags_v3_inv2cs.tsv \
      --comp $AT/comp_preds.pkl --comp-best $AT/comp_best.pkl --ref $S1 --armd $B/preds_base_v3_dir_8k.jsonl \
      --trees-all $T/preds_trees_all_*.jsonl --trees-obs $X/preds_trees_obs_all_families.jsonl \
      --unclear $B/preds_base_v3_dirunc_8k_sub300.jsonl --reader $R --trees-key $K --out $X/table_${K}_$R.txt \
      > /dev/null 2> $X/table_${K}_$R.err
    echo "trees_table $K $R rc $?" >> $X/report.txt
  done
  TREES_KEY=$K $PY $E/arms/trees_recount.py $Q $E/inv2cs/flagged_any.tsv $E/line_flags_v3_inv2cs.tsv $B/preds_base_v3_dir_8k.jsonl \
    $S1 $X/preds_trees_obs_all_families.jsonl $B/preds_base_v3_dirunc_8k_sub300.jsonl $T/preds_trees_all_*.jsonl > $X/recount_$K.txt 2>&1
  echo "trees_recount $K rc $?" >> $X/report.txt
done
echo "TREES_SCORE_DONE $(date '+%F %T')" >> $X/report.txt
cat $X/report.txt
