#!/bin/bash
# Added-seed tables for T4 / T3 / T2pub (coordinator 12-28): per-line and paired fcr1g17 - cs3 tables from the strict
# loader (cells.py), rescored on the record file data/<F>.jsonl, CPU only. Same scripts as tables_t1pub.sh.
#   bash tables_ext.sh T4 8      -> seeds 0-8, 0-2, 3-8
# Writes /storage/wxu/done_c2/seeds_ext/tables/{line_*,pair3_*}.{md,json}; any incomplete line stops it.
set -euo pipefail
F=${1:?family}; K=${2:?last seed}
D=/storage/wxu/done_c2
cd $D
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1
H=/storage/wxu/dopt/repo/harness
PF=data/$F.jsonl
T=seeds_ext/tables
mkdir -p $T
CS3=seeds_ext/meas_cs3_$F/runs/sft/episodes_$F/cs3_qwen35_9b
FCR=seeds_ext/meas_fcr1g17_$F/runs/episodes_$F/fcr1_qwen35_9b_g17
for R in 0-$K 0-2 3-$K; do
  PYTHONPATH=code:$H $DOPT_PY code/line_sb.py $PF $T/line_${F}_s${R}.json $R "cs3=$CS3" "fcr1g17=$FCR" > $T/line_${F}_s${R}.md
  PYTHONPATH=code/pair3k:code:$H PAIR_SEEDS=$(seq -s, ${R%-*} ${R#*-}) $DOPT_PY code/pair3k/pair3_fam.py \
    --family $F --ref "$CS3/*__s{k}.jsonl" --ref-name cs3 --arm "fcr1g17=$FCR/*__s{k}.jsonl" --problems $PF \
    --out $T/pair3_fcr1g17_vs_cs3_${F}_s$R
done
ls -l $T
