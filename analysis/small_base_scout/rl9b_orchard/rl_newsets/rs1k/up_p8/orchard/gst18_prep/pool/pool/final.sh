#!/bin/bash
# final.sh: stage 18's pools from the complete bank, their row checks, sha1 lists, then installed as pool_gst18 and gen_gst18
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; G=$R9/gst18_prep; T=$G/final
[ ! -e $R9/pool_gst18 ] && [ ! -e $R9/gen_gst18 ] || { echo "installed already"; exit 1; }
mkdir -p $G/b/bank; cd $G/b/bank; tar xzf $G/bank_part/bank_final.tgz; md5sum -c --quiet MD5_bank.txt
source $G/env18.sh; rm -rf $T; mkdir -p $T
$DOPT_PY $G/pool/build_pool.py $G/b/bank $T
$DOPT_PY $G/check/rows18.py $G/b/bank $T/pool_gst18 $T/gen_gst18 | tee $G/check/rows18.out
(cd $T/pool_gst18 && sha1sum pool.jsonl d0/*.jsonl anchors/*.jsonl > POOL_SHA1.txt)
(cd $T/gen_gst18 && sha1sum index.jsonl logs/*.jsonl > POOL_SHA1.txt)
mv $T/pool_gst18 $R9/pool_gst18; mv $T/gen_gst18 $R9/gen_gst18
wc -l $R9/pool_gst18/POOL_SHA1.txt $R9/gen_gst18/POOL_SHA1.txt
echo FINAL_OK
