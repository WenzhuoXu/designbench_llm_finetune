#!/bin/bash
# T1pub added seeds: per-line and paired tables from the strict loader (cells.py), CPU only.
#   bash tables_t1pub.sh                 -> cs3, fcr1g17
#   bash tables_t1pub.sh pkb1            -> adds pkb1g18 and its pairs
# Writes /storage/wxu/done_c2/seeds_t1pub/tables/{line_*,pair3_*}.{md,json}; any incomplete line stops it (cells.require).
set -euo pipefail
D=/storage/wxu/done_c2
cd $D
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1
H=/storage/wxu/dopt/repo/harness
PF=data/T1pub.jsonl
T=seeds_t1pub/tables
mkdir -p $T
CS3=seeds_t1pub/meas_cs3/runs/sft/episodes_T1pub/cs3_qwen35_9b
FCR=seeds_t1pub/meas_fcr1_qwen35_9b_g17/runs/episodes_T1pub/fcr1_qwen35_9b_g17
PKB=seeds_t1pub/meas_pkb1_qwen35_9b_g18/runs/episodes_T1pub/pkb1_qwen35_9b_g18
LINES=("cs3=$CS3" "fcr1g17=$FCR")
[ "${1:-}" = pkb1 ] && LINES+=("pkb1g18=$PKB")
seq_csv() { seq -s, "$1" "$2"; }

for R in 0-20 3-20 0-2; do
  PYTHONPATH=code:$H $DOPT_PY code/line_sb.py $PF $T/line_T1pub_s${R}.json $R "${LINES[@]}" \
    > $T/line_T1pub_s${R}.md
done

pair() {  # name arm_dir ref_dir ref_name range
  local nm=$1 A=$2 B=$3 rn=$4 lo=${5%-*} hi=${5#*-}
  PYTHONPATH=code/pair3k:code:$H PAIR_SEEDS=$(seq_csv $lo $hi) $DOPT_PY code/pair3k/pair3_fam.py \
    --family T1pub --ref "$B/*__s{k}.jsonl" --ref-name $rn --arm "$nm=$A/*__s{k}.jsonl" --problems $PF \
    --out $T/pair3_${nm}_vs_${rn}_T1pub_s$5
}
for R in 0-20 3-20 0-2; do
  pair fcr1g17 $FCR $CS3 cs3 $R
  if [ "${1:-}" = pkb1 ]; then
    pair pkb1g18 $PKB $CS3 cs3 $R
    pair fcr1g17 $FCR $PKB pkb1g18 $R
  fi
done
ls -l $T
