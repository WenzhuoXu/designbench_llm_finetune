#!/bin/bash
# pull5.sh IN_DIR|- JOB LOG: drc copy (ep/, rounds.json) into rev16_build/t4new/run, merge with Orchard's own rounds, entries, values, labels.
set -euo pipefail
B=/project/community/wxu2/dopt_b1_9b/rev16_build; PY=/project/community/wxu2/envs/verl/bin/python
IN=$1; JOB=$2; LOG=$3
if [ -d $IN ]; then
  for f in $IN/ep/*.jsonl; do
    b=$(basename $f)
    if [ -e $B/t4new/run/ep/$b ]; then cmp $f $B/t4new/run/ep/$b; else cp $f $B/t4new/run/ep/.$b.tmp; mv $B/t4new/run/ep/.$b.tmp $B/t4new/run/ep/$b; fi
  done
  cp $IN/rounds.json $B/t4new/run/.rounds.tmp; mv $B/t4new/run/.rounds.tmp $B/t4new/run/rounds_drc.json
fi
$PY $B/code/t4new_merge.py $B/t4new
cp $B/t4new/records_labelled.jsonl $B/dbg/lab_prev.jsonl
srun --overlap --jobid $JOB -n1 -c8 nice -n 10 bash $B/code/rs16_t4rounds.sh 8 > $LOG 2>&1 || { echo FAILED; tail -20 $LOG; exit 1; }
[ "$(sort $B/dbg/lab_prev.jsonl | comm -23 - <(sort $B/t4new/records_labelled.jsonl) | wc -l)" = 0 ] && echo "earlier labels unchanged"
head -14 $LOG | cut -c1-200
grep -E "^(T4_board|value: finished|records with)" $LOG | cut -c1-220
md5sum $B/t4new/records_labelled.jsonl
$PY $B/dbg/round_sum.py
