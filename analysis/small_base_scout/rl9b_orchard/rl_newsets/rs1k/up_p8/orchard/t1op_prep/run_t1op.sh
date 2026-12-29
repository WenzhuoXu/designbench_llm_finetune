#!/bin/bash
# 13 design-0 solves (4 held out, 9 training), 4 at a time. Resumable: a written reading is kept.
set -uo pipefail
R9=/project/community/wxu2/dopt_b1_9b; P=$R9/t1op_prep; O=$P/readings; mkdir -p $O
source /project/community/wxu2/dopt/solvers/env.sh; source /project/community/wxu2/dopt/solvers/env_pinned.sh
TD=$(mktemp -d /tmp/t1op_XXXXXX); trap 'rm -rf "$TD"' EXIT
export AGF_TMP=$TD DOPT_AGFEAS=$R9/lab27/t1op/stack/agfeas DOPT_CODE=$R9/harness_t1op PYTHONPATH=$R9/harness_t1op OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
(cd $R9/lab27/t1op && md5sum -c --quiet $P/T1PUB_STACK_t1op.md5) || exit 3
for i in 0 1 2 3; do echo "$R9/rs1_prep/heldout/T1pub.jsonl $i $O/heldout_$i.json"; done > $TD/list
for i in 0 1 2 3 4 5 6 7 8; do echo "$R9/lab27/t1c/data/train.jsonl $i $O/train_$i.json"; done >> $TD/list
while read -r f i o; do [ -s $o ] || echo "$f $i $o"; done < $TD/list | xargs -r -P 4 -L 1 nice -n 10 $DOPT_PY $P/solve_t1op.py
echo "readings: $(ls $O/*.json | wc -l) of 13"
