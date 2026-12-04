#!/bin/bash
# Round-3 rows (coordinator 12-04, after trace job 777545): every eligible row of the 649-episode Flash 9B teacher set
# (new seeds s1-s3, s101-s104 on the same 200 v4 train problems; Drive copy of trace runs/harness/flash9b) under the
# rows_v4 rules (strata balance, heldout problems and groups of all four families excluded, no per-family cap), Qwen3.5-9B
# tokenizer, built without drc's replay step (rows_noreplay.py: replay was verified on trace, 649/649, 0 mismatches;
# drc's XFOIL replay diverges on T2); then count_r3.py adds the 1,103 round-2 rows left out by the 14 h cap and writes
# rows_r3.jsonl. CPU only, niced (round 2 trains on GPU 4 meanwhile).
set -uo pipefail
W=/home/wxu/dopt_9b; R3=$W/rows_r3; H=$W/repo_meas; SOLV=/storage/wxu/dopt/solvers; V4=/storage/wxu/dopt/data/families/v4
MODEL=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
SRC=gdrive:dopt_backup/trace/scratch/dopt/runs/harness/flash9b
mkdir -p $R3/logs $R3/src
if [ "$(ls $R3/src/teacher_dsv41f 2>/dev/null | grep -c 'jsonl$')" -ne 649 ]; then
  rclone copy $SRC/teacher_dsv41f $R3/src/teacher_dsv41f --transfers 8 > $R3/logs/rclone.log 2>&1 || { echo "rclone failed"; exit 3; }
  rclone copy $SRC $R3/src --include 'manifest.*' --include 'plan*.tsv' --include 'balance_v4*' >> $R3/logs/rclone.log 2>&1
  rclone check $SRC/teacher_dsv41f $R3/src/teacher_dsv41f --one-way >> $R3/logs/rclone.log 2>&1 || { echo "rclone check failed"; exit 3; }
fi
N=$(ls $R3/src/teacher_dsv41f | grep -c 'jsonl$'); echo "episodes: $N"; [ $N -eq 649 ] || exit 3
for F in T1 T2 T3 T4; do
  rm -rf $R3/teacher/teacher_$F; mkdir -p $R3/teacher/teacher_$F/teacher_dsv41f
  ln -s $R3/src/teacher_dsv41f/${F}_*.jsonl $R3/teacher/teacher_$F/teacher_dsv41f/
  echo "$F episodes $(ls $R3/teacher/teacher_$F/teacher_dsv41f | wc -l)"
done
export DOPT_CODE=$H; source $SOLV/env.sh; export PYTHONPATH=$H
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 TMPDIR=$W/tmp
HELD=$V4/T1/heldout.jsonl,$V4/T2/heldout.jsonl,$V4/T3/heldout.jsonl,$V4/T4/heldout.jsonl
rm -f $R3/rows_T?.jsonl $R3/rows_T?.jsonl.report.json $R3/rows_r3.jsonl $R3/rows_r3.report.*
for F in T1 T2 T3 T4; do
  nice -n 15 $DOPT_PY $W/rows_r2/code/rows_noreplay.py rows --episodes $R3/teacher/teacher_$F --problems $V4/$F/train.jsonl \
    --exclude-problems-of $HELD --tokenizer $MODEL --balance strata --quota 100000 --out $R3/rows_$F.jsonl \
    > $R3/logs/rows_$F.log 2>&1 &
done
RC=0; for j in $(jobs -p); do wait $j || RC=$?; done
echo "rows exit $RC"; for F in T1 T2 T3 T4; do echo "$F: $(tail -c 400 $R3/logs/rows_$F.log)"; done
[ $RC -eq 0 ] || exit 2
python3 $R3/code/count_r3.py $R3 $W/rows_r2 ${RATE:-2650} $R3/rows_r3
