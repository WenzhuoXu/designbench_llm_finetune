#!/bin/bash
# Review 12-29, Task 9.6: S_40 tables with base 27B, ten held-out T4 boards, same tools and rescoring as tables_ext.sh.
# CPU only. Writes rev1229/r10/t96/{line_*,pair3_*}.
set -euo pipefail
D=/storage/wxu/done_c2; cd $D
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1
H=/storage/wxu/dopt/repo/harness; PF=data/T4.jsonl; T=rev1229/r10/t96; mkdir -p $T
CS3=seeds_ext/meas_cs3_T4/runs/sft/episodes_T4/cs3_qwen35_9b
FCR=seeds_ext/meas_fcr1g17_T4/runs/episodes_T4/fcr1_qwen35_9b_g17
B27=seeds_ext/meas_27b_T4/runs/episodes_T4/base_qwen38
for R in 0-8 0-2 3-8; do
  PYTHONPATH=code:$H $DOPT_PY code/line_sb.py $PF $T/line_T4_s$R.json $R "base27b=$B27" "fcr1g17=$FCR" "cs3=$CS3" > $T/line_T4_s$R.md
  for A in fcr1g17 cs3; do
    [ $A = cs3 ] && E=$CS3 || E=$FCR
    PYTHONPATH=code/pair3k:code:$H PAIR_SEEDS=$(seq -s, ${R%-*} ${R#*-}) $DOPT_PY code/pair3k/pair3_fam.py \
      --family T4 --ref "$B27/*__s{k}.jsonl" --ref-name base27b --arm "$A=$E/*__s{k}.jsonl" --problems $PF \
      --out $T/pair3_${A}_vs_base27b_T4_s$R
  done
done
ls -l $T
