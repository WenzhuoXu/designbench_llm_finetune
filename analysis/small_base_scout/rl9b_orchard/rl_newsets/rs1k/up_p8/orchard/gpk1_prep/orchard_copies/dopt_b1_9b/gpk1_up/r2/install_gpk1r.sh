#!/bin/bash
# install_gpk1r.sh UPLOAD_DIR: reinstall of gpk1's chain stages under new names after the 12-23 07:21 aborts (98y4b lost B to
# the solver env.sh in phase A; 98z1 / 98z2 then aborted on the missing bridge DONE). New files only, temp name + mv, no CR:
#   $R9/gpk1_bcode2  run_gpk1b2_orch.sh (B reset after env.sh) + the four python files, MD5SUMS
#   $R9/gpk1_s2      run_98z_gpk1.sh (ME 98z4_gpk1_9b), SPEC.env, START.env, MD5_stage.txt
#   stages           98z3_gpk1b_9b.sh, 98z4_gpk1_9b.sh, 98z5_evalgpk1_9b.sh (the last made here from 98z2's entry, name only)
set -euo pipefail
U=${1:?UPLOAD_DIR}
W=/project/community/wxu2; R9=$W/dopt_b1_9b; ST=$W/dopt_sft/stages
FILES="render_gpk1.py bridge_gen.py bridge_select.py textmet.py"
for d in $R9/gpk1_bcode2 $R9/gpk1_s2 $ST/98z3_gpk1b_9b.sh $ST/98z4_gpk1_9b.sh $ST/98z5_evalgpk1_9b.sh; do
  [ ! -e $d ] || { echo "exists: $d"; exit 2; }; done
! grep -rlI $'\r' $U || { echo "CR characters in the upload"; exit 2; }
rm -rf $R9/gpk1_bcode2.tmp; mkdir -p $R9/gpk1_bcode2.tmp
cp $U/run_gpk1b2_orch.sh $R9/gpk1_bcode2.tmp/; for f in $FILES; do cp $U/code/$f $R9/gpk1_bcode2.tmp/; done
bash -n $R9/gpk1_bcode2.tmp/run_gpk1b2_orch.sh
( cd $R9/gpk1_bcode2.tmp && md5sum run_gpk1b2_orch.sh $FILES > MD5SUMS )
mv $R9/gpk1_bcode2.tmp $R9/gpk1_bcode2
rm -rf $R9/gpk1_s2.tmp; mkdir -p $R9/gpk1_s2.tmp
cp $U/gpk1_s2/{run_98z_gpk1.sh,SPEC.env,START.env} $R9/gpk1_s2.tmp/
bash -n $R9/gpk1_s2.tmp/run_98z_gpk1.sh
( cd $R9/gpk1_s2.tmp && md5sum run_98z_gpk1.sh SPEC.env START.env > MD5_stage.txt )
mv $R9/gpk1_s2.tmp $R9/gpk1_s2
sed -e 's|^ME=98z2_evalgpk1_9b$|ME=98z5_evalgpk1_9b|' -e 's|stage 98z_gpk1_9b has not finished|stage 98z4_gpk1_9b has not finished|' \
    -e '2s|^# 98z2_evalgpk1_9b |# 98z5_evalgpk1_9b (rerun of 98z2_evalgpk1_9b, which aborted only because gpk1 had not run) |' \
    $ST/98z2_evalgpk1_9b.sh > $U/stage_entries/98z5_evalgpk1_9b.sh
grep -q '^ME=98z5_evalgpk1_9b$' $U/stage_entries/98z5_evalgpk1_9b.sh
for e in 98z3_gpk1b_9b.sh 98z4_gpk1_9b.sh 98z5_evalgpk1_9b.sh; do
  bash -n $U/stage_entries/$e
  cp $U/stage_entries/$e $ST/.$e.tmp && chmod 755 $ST/.$e.tmp && mv $ST/.$e.tmp $ST/$e
done
{ echo "# install_gpk1r.sh $(date '+%F %T')"; md5sum $R9/gpk1_bcode2/* $R9/gpk1_s2/* $ST/98z3_gpk1b_9b.sh $ST/98z4_gpk1_9b.sh $ST/98z5_evalgpk1_9b.sh; } > $R9/gpk1_s2.MD5_install.txt
cat $R9/gpk1_s2.MD5_install.txt
LC_ALL=C ls $ST | grep -v '\.done$' | tail -6
