#!/bin/bash
# T4 board records up to the first missing index (one core, about 1-2 s of solving a new board); old records are kept as they are
W=/trace/scratch/biosimmlab/wxu2/dopt; T=$W/t4new
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$W/t4r2/harness_v42:$W/t4r2
cp -p $T/records.jsonl $T/records_prev.jsonl
date
$W/envs/harness/bin/python $T/t4new_rec.py $T/gen $W/data/families/v4.2/T4/train.jsonl $W/t4r2/chk/T4_board_0011.json $T/records.jsonl
echo rc=$?
head -n $(wc -l < $T/records_prev.jsonl) $T/records.jsonl | cmp - $T/records_prev.jsonl && echo "old records unchanged"
md5sum $T/records.jsonl; date
