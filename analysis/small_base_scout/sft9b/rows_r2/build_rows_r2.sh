#!/bin/bash
# Round-2 rows (owner 12-04 10:05), CPU only: dopt.cli rows over the 200 Flash v4 train episodes (Drive copy of trace
# runs/harness/v4/teacher_T*), the rows_v4 rules (strata balance, replay-verified, heldout problems and groups of all
# four families excluded) with no per-family cap (--quota 100000), rendered with the Qwen3.5-9B tokenizer; one process
# per family; then count_r2.py (length drop at 65,536, table, time estimate, cap if over 14 h).
set -uo pipefail
W=/home/wxu/dopt_9b; R2=$W/rows_r2; H=$W/repo_meas; SOLV=/storage/wxu/dopt/solvers; V4=/storage/wxu/dopt/data/families/v4
MODEL=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
mkdir -p $R2/logs
export DOPT_CODE=$H; source $SOLV/env.sh; export PYTHONPATH=$H
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 TMPDIR=$W/tmp
HELD=$V4/T1/heldout.jsonl,$V4/T2/heldout.jsonl,$V4/T3/heldout.jsonl,$V4/T4/heldout.jsonl
for F in T1 T2 T3 T4; do
  $DOPT_PY $R2/code/rows_noreplay.py rows --episodes $W/rowcheck/teacher/teacher_$F --problems $V4/$F/train.jsonl \
    --exclude-problems-of $HELD --tokenizer $MODEL --balance strata --quota 100000 --out $R2/rows_$F.jsonl \
    > $R2/logs/rows_$F.log 2>&1 &
done
RC=0; for j in $(jobs -p); do wait $j || RC=$?; done
echo "rows exit $RC"; for F in T1 T2 T3 T4; do echo "$F: $(tail -c 400 $R2/logs/rows_$F.log)"; done
[ $RC -eq 0 ] || exit 2
# round 1 wall: stage 4 START 00:35:00 -> END 06:48:50 = 22,430 s
python3 $R2/code/count_r2.py $R2 $W/rows/rows_9b.jsonl 22430 14 $R2/rows_r2
