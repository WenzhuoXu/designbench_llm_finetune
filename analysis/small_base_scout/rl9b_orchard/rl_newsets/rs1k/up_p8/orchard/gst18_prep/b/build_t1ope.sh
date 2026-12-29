#!/bin/bash
# lab27/t1ope/stack <- lab27/t1opw/stack: one more stored metric (stage 18, B2), for training only. New directory; held-out readings stay on t1opw.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; P=$R9/gst18_prep/b; S=$R9/lab27/t1opw/stack; D=$R9/lab27/t1ope
[ ! -e $D ] || { echo "exists: $D"; exit 3; }
mkdir -p $D.tmp/stack
tar -C $S --exclude=__pycache__ -cf - . | tar -C $D.tmp/stack -xf -
python3 $P/patch_t1ope.py $D.tmp/stack $S $D/stack
mv $D.tmp $D
(cd $D && find stack -type f | LC_ALL=C sort | xargs md5sum) > $P/STACK_t1ope.md5.tmp && mv $P/STACK_t1ope.md5.tmp $P/STACK_t1ope.md5
echo "$D: $(wc -l < $P/STACK_t1ope.md5) files"; diff -r --exclude=__pycache__ $S $D/stack || true
