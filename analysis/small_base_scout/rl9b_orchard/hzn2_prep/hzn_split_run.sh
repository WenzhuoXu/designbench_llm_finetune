#!/bin/bash
# hzn split (coordinator 12-08 14:45): CPU readout on the finished hzn1 and hzn2 runs, no generation.
W=/project/community/wxu2
R9=$W/dopt_b1_9b
B=$W/dopt/solvers
H=$R9/harness
S=$R9/hzn_split
V4=$W/dopt/data/families/v4
PROBS="$V4/T1/train.jsonl $V4/T2/train.jsonl $V4/T3/train.jsonl $V4/T4/train.jsonl $R9/hzn1/problems_r3add/T1/train_r3add.jsonl $R9/hzn1/problems_r3add/T2/train_r3add.jsonl $R9/hzn1/problems_r3add/T3/train_r3add.jsonl $R9/hzn1/problems_r3add/T4/train_r3add.jsonl"
source $B/env.sh
[ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$R9/hzn1
PA=$(for f in $PROBS; do printf -- '--problems %s ' $f; done)
cd $S
echo "start $(date '+%F %T')"
$DOPT_PY $S/hzn_split.py --mode hzn1 --run $R9/hzn1/run --starts $R9/hzn1/starts_hzn1.jsonl $PA --out $S/hzn1_split > $S/hzn1.log 2>&1 &
$DOPT_PY $S/hzn_split.py --mode hzn2 --run $R9/hzn2/run --starts $R9/hzn2/starts_hzn2.jsonl $PA --out $S/hzn2_split > $S/hzn2.log 2>&1 &
wait
echo "end $(date '+%F %T')"
tail -n 2 $S/hzn1.log $S/hzn2.log
