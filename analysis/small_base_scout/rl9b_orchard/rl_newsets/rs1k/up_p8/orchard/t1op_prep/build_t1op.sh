#!/bin/bash
# Copies for the t1op interface (12-28): new directories only, nothing installed into a stage.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b
P=$R9/t1op_prep
for d in harness_t1op lab27/t1op; do [ ! -e $R9/$d ] || { echo "exists: $d"; exit 3; }; done
source /project/community/wxu2/dopt/solvers/env.sh
mkdir -p $R9/harness_t1op.tmp $R9/lab27/t1op.tmp/data
cp -r $R9/harness_rs1/. $R9/harness_t1op.tmp/
cp -r $R9/lab27/t1c/stack $R9/lab27/t1op.tmp/stack
find $R9/harness_t1op.tmp $R9/lab27/t1op.tmp/stack/agfeas -maxdepth 6 -name __pycache__ -prune -exec rm -r {} +
rm -f $R9/lab27/t1op.tmp/stack/heldout.jsonl $R9/lab27/t1op.tmp/stack/agfeas/*.orig $R9/lab27/t1op.tmp/stack/agfeas/obj/*.orig
mv $R9/harness_t1op.tmp $R9/harness_t1op
mv $R9/lab27/t1op.tmp $R9/lab27/t1op
$DOPT_PY $P/build_t1op.py $R9
cd $R9/lab27/t1op
md5sum stack/agfeas/agfeas_eval.py stack/agfeas/obj/sor.py stack/ngspice_trace/ngspice.sh stack/ngspice_trace/ngspice > $P/T1PUB_STACK_t1op.md5.tmp
mv $P/T1PUB_STACK_t1op.md5.tmp $P/T1PUB_STACK_t1op.md5
cat $P/T1PUB_STACK_t1op.md5
echo; diff -rq $R9/harness_rs1/dopt $R9/harness_t1op/dopt | grep -v __pycache__ || true
diff -rq $R9/lab27/t1c/stack $R9/lab27/t1op/stack | grep -v __pycache__ || true
