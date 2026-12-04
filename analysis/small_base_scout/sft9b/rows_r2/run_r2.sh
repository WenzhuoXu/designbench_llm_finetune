#!/bin/bash
# Round 2 chain (owner 12-04 10:05): rows (CPU) then training on GPU 4 at once. lr: peak 1e-4 (round 1's peak), warm-up
# 10 optimizer steps (AdamW restarts from zero moments), cosine to 0 at the end of the one pass.
set -uo pipefail
W=/home/wxu/dopt_9b; R2=$W/rows_r2
rm -f $R2/rows_T?.jsonl $R2/rows_T?.jsonl.report.json $R2/rows_r2.jsonl $R2/rows_r2.report.*
bash $R2/code/build_rows_r2.sh || { echo "rows failed"; exit 2; }
N=$(wc -l < $R2/rows_r2.jsonl)
STEPS=$(( (N + 15) / 16 ))
WR=$(python3 -c "print(9.5 / $STEPS)")
echo "round 2: $N rows, $STEPS steps, warmup_ratio $WR (ceil -> 10 steps)"
LR=1.0e-4 WARMUP_RATIO=$WR bash $W/code_r2/dopt9b_sft_r2.sh
