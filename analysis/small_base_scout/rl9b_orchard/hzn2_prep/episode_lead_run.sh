#!/bin/bash
# Readout A (coordinator 12-08 16:35): teacher vs cs3 over whole episodes on the 200 v4 train problems, seed 0. CPU only.
W=/project/community/wxu2
R9=$W/dopt_b1_9b
B=$W/dopt/solvers
H=$R9/harness
S=$R9/hzn_split
V4=$W/dopt/data/families/v4
source $B/env.sh
[ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H
PA="--problems $V4/T1/train.jsonl --problems $V4/T2/train.jsonl --problems $V4/T3/train.jsonl --problems $V4/T4/train.jsonl"
cd $S
echo "start $(date '+%F %T')"
$DOPT_PY $S/episode_lead.py --teacher $R9/hzn2/teacher_v4 --cs3 $R9/pool_v1_9b/episodes $PA --out $S/epA_lin > $S/epA_lin.log 2>&1 &
$DOPT_PY $S/episode_lead.py --teacher $R9/hzn2/teacher_v4 --cs3 $R9/pool_v1_9b/episodes $PA --out $S/epA_log --t4-log > $S/epA_log.log 2>&1 &
wait
echo "end $(date '+%F %T')"
tail -n 3 $S/epA_lin.log $S/epA_log.log
