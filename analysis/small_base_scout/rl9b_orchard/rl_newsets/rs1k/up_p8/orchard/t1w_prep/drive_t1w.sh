#!/bin/bash
# Drive copy: each stack as one tar beside its md5 list and the build, check and stage files
set -uo pipefail
R9=/project/community/wxu2/dopt_b1_9b; D=$R9/t1w_prep/drive; mkdir -p $D/t1pubw
for S in t1w t1opw; do tar -C $R9/lab27/$S --sort=name -czf $D/lab27_${S}_stack.tar.gz stack; done
cp $R9/t1w_prep/{build_t1w.sh,patch_t1w.py,row_check.py,verify4.py,run_check.sh,run_check.out,tabtest.sh,STACK_t1w.md5,STACK_t1opw.md5} $D/
cp $R9/t1w_prep/{row_check_t1w.json,row_check_t1opw.json,verify4.json} $D/ 2>/dev/null
cp $R9/t1pubw/* $D/t1pubw/
(cd $D && md5sum *.* > MD5.tmp && mv MD5.tmp MD5_DRIVE.txt)
~/bin/gbk.sh $D orchard/project/dopt_b1_9b/t1w_prep keep 2>&1 | tail -4; echo "drive rc ${PIPESTATUS[0]}"
