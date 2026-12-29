#!/bin/bash
# Stage 18 A1 (order 12-29 04:10): harness_t1opw = harness_t1op with (1) the offset's sign in the one-line summary of an older T1pub design,
# (2) the default stack lab27/t1opw/stack, (3) one stored number late_err passed on when the stack reports it (stage 18 B2; t1opw does not).
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; P=$R9/gst18_prep/a1
[ ! -e $R9/harness_t1opw ] || { echo "exists"; exit 3; }
(cd $R9/harness_t1op && md5sum -c --quiet $R9/t1op_prep/HARNESS_T1OP.md5)
mkdir $R9/harness_t1opw.tmp
tar -C $R9/harness_t1op --exclude=__pycache__ -cf - . | tar -C $R9/harness_t1opw.tmp -xf -
python3 $P/patch_a1.py $R9/harness_t1opw.tmp
mv $R9/harness_t1opw.tmp $R9/harness_t1opw
(cd $R9/harness_t1opw && find dopt -type f | LC_ALL=C sort | xargs md5sum) > $P/HARNESS_T1OPW.md5.tmp && mv $P/HARNESS_T1OPW.md5.tmp $P/HARNESS_T1OPW.md5
wc -l $P/HARNESS_T1OPW.md5; md5sum $P/HARNESS_T1OPW.md5
diff -r --exclude=__pycache__ $R9/harness_t1op $R9/harness_t1opw || true
