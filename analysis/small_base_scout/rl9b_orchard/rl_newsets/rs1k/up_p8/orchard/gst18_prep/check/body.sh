#!/bin/bash
# body.sh: run_gst18.sh's checks before the GPU wait, with each START.env, then the walk on the installed pools
R9=/project/community/wxu2/dopt_b1_9b; G=$R9/gst18_prep; export CHAIN_DIR=/project/community/wxu2/dopt_sft
for k in fcr1g17 tlc17b; do
  X=$G/bodytest_$k; rm -rf $X; cp -r $R9/gst18_s $X; cp $G/src/gst18_s/START.env.$k $X/START.env
  (cd $X && md5sum SPEC.env START.env run_gst18.sh HARNESS_T1OPW.md5 STACK_t1ope.md5 > MD5_stage.txt)
  GST18_WALK_X=$X GST18_WALK_RUN=$G/bodyrun_$k bash $X/run_gst18.sh; echo "rc $?"; cat $G/bodyrun_$k/ABORTED 2>/dev/null
done
rm -rf $R9/gst18_walk
WALK_RUN=$R9/gst18_walk WALK_THREADS=12 WALK_SLOTS="[4,5,6,7,8,9,50,51]" bash $G/check/walk.sh
grep -v "Warning\|out\[\|a = \|b = \|c = " $R9/gst18_walk/walk.log | cut -c1-900 | tail -60
