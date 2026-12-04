#!/bin/bash
# Row check job (CPU only): Flash source episodes from Drive, then rowcheck.py against rows_v4 / rows_9b.
set -uo pipefail
W=/home/wxu/dopt_9b; RC=$W/rowcheck
mkdir -p $RC/teacher
for F in T1 T2 T3 T4; do
  rclone copy gdrive:dopt_backup/trace/scratch/dopt/runs/harness/v4/teacher_$F $RC/teacher/teacher_$F --transfers 8 \
    >> $RC/rclone.log 2>&1 || { echo "rclone $F failed"; exit 2; }
done
echo "episodes: $(find $RC/teacher -name '*.jsonl' | wc -l)"
nice -n 10 python3 $RC/code/rowcheck.py $W/rows/src/rows_v4.jsonl $W/rows/rows_9b.jsonl $RC/teacher $RC/rowcheck
