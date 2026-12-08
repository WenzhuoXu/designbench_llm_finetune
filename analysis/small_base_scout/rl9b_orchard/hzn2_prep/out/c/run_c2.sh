#!/bin/bash
W=/project/community/wxu2
R9=$W/dopt_b1_9b
B=$W/dopt/solvers
H=$R9/harness
S=$R9/hzn_split
D=$W/dopt/data/families
source $B/env.sh
[ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$R9/hzn1:$R9/hzn2:$S
TR="--problems $D/v4/T1/train.jsonl --problems $D/v4/T2/train.jsonl --problems $D/v4/T3/train.jsonl --problems $D/v4/T4/train.jsonl"
ADD="--problems $R9/hzn1/problems_r3add/T1/train_r3add.jsonl --problems $R9/hzn1/problems_r3add/T2/train_r3add.jsonl --problems $R9/hzn1/problems_r3add/T3/train_r3add.jsonl --problems $R9/hzn1/problems_r3add/T4/train_r3add.jsonl"
cd $S
$DOPT_PY $S/c_perstart.py --mode hzn1 --run $R9/hzn1/run --starts $R9/hzn1/starts_hzn1.jsonl $TR $ADD > $S/c_perstart.txt 2>&1
$DOPT_PY $S/c_perstart.py --mode hzn2 --run $R9/hzn2/run --starts $R9/hzn2/starts_hzn2.jsonl $TR $ADD >> $S/c_perstart.txt 2>&1
cat $S/c_perstart.txt
