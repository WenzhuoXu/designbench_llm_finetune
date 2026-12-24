#!/bin/bash
# install_mpr1.sh UPLOAD_DIR code|stages: installs stage 15 on Orchard (new files only; temp name + mv).
#   code    $R9/impl_mpr1c (impl_gpk1h + the upload's impl_mpr1 files, MD5SUMS) and $R9/mpr1_s3 (MD5_stage.txt; measure_orch_mpr1.sh is
#           made here from rs1_prep/measure_orch_rs1.sh). impl_mpr1|b and mpr1_s|2 are the versions before the adapter-served sync and before the sampler-true policy term (12-24)
#   stages  dopt_sft/stages/98zl_mpr1_9b.sh and 98zm_evalmpr1_9b.sh (after pool_mpr1 is frozen)
set -euo pipefail
U=$1; W=/project/community/wxu2; R9=$W/dopt_b1_9b; S=$W/dopt_sft/stages
if grep -rlq $'\r' $U; then echo "CR in $(grep -rl $'\r' $U | head -3)"; exit 1; fi
case $2 in
code)
  for d in impl_mpr1c mpr1_s3; do [ ! -e $R9/$d ] || { echo "$R9/$d exists"; exit 1; }; done
  rm -rf $R9/impl_mpr1c.tmp; cp -r $R9/impl_gpk1h $R9/impl_mpr1c.tmp
  rm -rf $R9/impl_mpr1c.tmp/MD5SUMS; find $R9/impl_mpr1c.tmp -name __pycache__ -type d -prune -exec rm -rf {} +
  cp -r $U/impl_mpr1/. $R9/impl_mpr1c.tmp/
  (cd $R9/impl_mpr1c.tmp && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS)
  rm -rf $R9/mpr1_s3.tmp; mkdir $R9/mpr1_s3.tmp; cp $U/mpr1_s/* $R9/mpr1_s3.tmp/
  Q=$R9/rs1_prep/measure_orch_rs1.sh; [ "$(md5sum < $Q | cut -d' ' -f1)" = "$(cat $Q.md5)" ] || { echo "$Q changed"; exit 1; }
  sed 's|merged bf16; \$MERGED|served as a LoRA module on the start, not merged; \$MERGED|' $Q > $R9/mpr1_s3.tmp/measure_orch_mpr1.sh
  [ "$(diff $Q $R9/mpr1_s3.tmp/measure_orch_mpr1.sh | grep -c '^>')" -eq 1 ] || { echo "measure copy: not one changed line"; exit 1; }
  md5sum < $R9/mpr1_s3.tmp/measure_orch_mpr1.sh | cut -d' ' -f1 > $R9/mpr1_s3.tmp/measure_orch_mpr1.sh.md5
  (cd $R9/mpr1_s3.tmp && md5sum $(ls | grep -v MD5_stage.txt) > MD5_stage.txt)
  mv $R9/impl_mpr1c.tmp $R9/impl_mpr1c; mv $R9/mpr1_s3.tmp $R9/mpr1_s3
  cat $R9/mpr1_s3/MD5_stage.txt; (cd $R9/impl_mpr1c && diff <(cd ../impl_gpk1h && cat MD5SUMS | sort -k2) <(sort -k2 MD5SUMS) || true) ;;
stages)
  [ -s $R9/pool_mpr1/POOL_SHA1.txt ] || { echo "pool_mpr1 not frozen"; exit 1; }
  for f in 98zl_mpr1_9b 98zm_evalmpr1_9b; do
    [ ! -e $S/$f.sh ] || { echo "$S/$f.sh exists"; exit 1; }
    cp $U/stage/$f.sh $S/.$f.sh.tmp && mv $S/.$f.sh.tmp $S/$f.sh; md5sum $S/$f.sh
  done ;;
esac
