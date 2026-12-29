#!/bin/bash
# install_stage.sh prep | start fcr1g17|tlc17b
#   prep    gst18_s (SPEC with the pool's sha1, body, md5 lists; no START.env) and gst18_ek. Needs pool_gst18, gen_gst18, pool_t1s8, impl_gst18.
#   start   START.env of the confirmed start, MD5_stage.txt, then the two stage files into the chain's stages/ (training, held-out measurement)
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; G=$R9/gst18_prep/src; S=$R9/gst18_s; ST=$W/dopt_sft/stages
put() { ! grep -q $'\r' "$1" || { echo "$1 holds CR"; exit 1; }; cp "$1" "$2.tmp$$"; chmod ${3:-644} "$2.tmp$$"; mv "$2.tmp$$" "$2"; }
case $1 in
prep)
  [ ! -e $S/MD5_stage.txt ] || { echo "$S is installed"; exit 1; }
  mkdir -p $S $R9/gst18_ek
  sed "s/^T3A_SHA1=.*/T3A_SHA1=$(sha1sum < $R9/pool_gst18/pool.jsonl | cut -c1-40)/" $G/gst18_s/SPEC.env > /tmp/spec$$; put /tmp/spec$$ $S/SPEC.env; rm /tmp/spec$$
  put $G/gst18_s/run_gst18.sh $S/run_gst18.sh 755
  put $R9/t1pubo/HARNESS_T1OPW.md5 $S/HARNESS_T1OPW.md5; put $R9/gst18_prep/b/STACK_t1ope.md5 $S/STACK_t1ope.md5
  for f in $(cd $G/gst18_ek && ls); do m=644; case $f in *.sh) m=755 ;; esac; put $G/gst18_ek/$f $R9/gst18_ek/$f $m; done
  (cd $R9/gst18_ek && ls | grep -v MD5_stage.txt | xargs md5sum > MD5_stage.txt)
  cat $S/SPEC.env; ls -la $S $R9/gst18_ek ;;
start)
  put $G/gst18_s/START.env.$2 $S/START.env
  (cd $S && md5sum SPEC.env START.env run_gst18.sh HARNESS_T1OPW.md5 STACK_t1ope.md5 > MD5_stage.txt)
  put $G/stage/98zz_yevalgst18_9b.sh $ST/98zz_yevalgst18_9b.sh 755
  put $G/stage/98zz_xgst18_9b.sh $ST/98zz_xgst18_9b.sh 755
  ls -la $ST | tail -5 ;;
esac
