#!/bin/bash
# install_gpk1c2.sh UPLOAD_DIR: gpk1 released with bridge4 as it is (coordinator, 12-23). New files only, temp + mv, no CR.
#   $R9/gpk1_s5 = gpk1_s4 with stage 98ze_gpk1c2_9b, run dir gpk1c2, eval dir gpk1c2_eval, no release check (code impl_gpk1c, pool_gpk1c)
#   stages 98ze_gpk1c2_9b.sh (from 98zc's entry) and 98zf_evalgpk1c2_9b.sh (from 98zd's entry)
set -euo pipefail
U=${1:?UPLOAD_DIR}
W=/project/community/wxu2; R9=$W/dopt_b1_9b; ST=$W/dopt_sft/stages
for d in $R9/gpk1_s5 $R9/gpk1c2 $R9/gpk1c2_eval $ST/98ze_gpk1c2_9b.sh $ST/98zf_evalgpk1c2_9b.sh; do [ ! -e $d ] || { echo "exists: $d"; exit 2; }; done
if grep -rlI $'\r' $U; then echo "CR characters in the upload"; exit 2; fi
rm -rf $R9/gpk1_s5.tmp; mkdir -p $R9/gpk1_s5.tmp
cp $U/gpk1_s5/{run_98z_gpk1.sh,SPEC.env,START.env,REFS_gpk1.env,eval_gpk1.sh,readouts_gpk1.sh} $R9/gpk1_s5.tmp/
(cd $R9/gpk1_s5.tmp && md5sum run_98z_gpk1.sh SPEC.env START.env > MD5_stage.txt && md5sum eval_gpk1.sh readouts_gpk1.sh REFS_gpk1.env > MD5SUMS_evalgpk1)
for f in run_98z_gpk1.sh eval_gpk1.sh readouts_gpk1.sh; do bash -n $R9/gpk1_s5.tmp/$f; done
mv $R9/gpk1_s5.tmp $R9/gpk1_s5
mkdir -p $U/stage_entries
sed -e 's|^ME=98zc_gpk1c_9b$|ME=98ze_gpk1c2_9b|' -e 's|\$R9/gpk1_s4|$R9/gpk1_s5|g' \
    -e '2s|^.*$|# 98ze_gpk1c2_9b: path stage 14 training, guided replies in their final form, released with bridge4 as it is (body in gpk1_s5, run dir gpk1c2)|' \
    $ST/98zc_gpk1c_9b.sh > $U/stage_entries/98ze_gpk1c2_9b.sh
sed -e 's|^ME=98zd_evalgpk1c_9b$|ME=98zf_evalgpk1c2_9b|' -e 's|gpk1c_eval|gpk1c2_eval|g' -e 's|\$R9/gpk1_s4|$R9/gpk1_s5|g' \
    -e 's|\$R9/gpk1c/DONE|$R9/gpk1c2/DONE|g' -e 's|98zc_gpk1c_9b|98ze_gpk1c2_9b|g' -e 's|gpk1c/ABORTED|gpk1c2/ABORTED|g' \
    -e '2s|^# 98zd_evalgpk1c_9b (evaluation of gpk1c, |# 98zf_evalgpk1c2_9b (evaluation of gpk1c2, released with bridge4 as it is; |' \
    $ST/98zd_evalgpk1c_9b.sh > $U/stage_entries/98zf_evalgpk1c2_9b.sh
grep -q '^ME=98ze_gpk1c2_9b$' $U/stage_entries/98ze_gpk1c2_9b.sh && grep -q 'R9/gpk1_s5' $U/stage_entries/98ze_gpk1c2_9b.sh
! grep -q 'gpk1_s4\|98zc\|gpk1c_eval\|gpk1c/' $U/stage_entries/98ze_gpk1c2_9b.sh
grep -q '^ME=98zf_evalgpk1c2_9b$' $U/stage_entries/98zf_evalgpk1c2_9b.sh && grep -q 'gpk1c2/DONE' $U/stage_entries/98zf_evalgpk1c2_9b.sh
! grep -q 'gpk1_s4\|gpk1c_eval\|gpk1c/\|98zd' $U/stage_entries/98zf_evalgpk1c2_9b.sh
for e in 98ze_gpk1c2_9b.sh 98zf_evalgpk1c2_9b.sh; do   # training first: an idle chain never sees the eval alone
  bash -n $U/stage_entries/$e
  cp $U/stage_entries/$e $ST/.$e.tmp && chmod 755 $ST/.$e.tmp && mv $ST/.$e.tmp $ST/$e
done
{ echo "# install_gpk1c2.sh $(date '+%F %T')"; md5sum $R9/gpk1_s5/* $ST/98ze_gpk1c2_9b.sh $ST/98zf_evalgpk1c2_9b.sh; } > $R9/gpk1_s5.MD5_install.txt
cat $R9/gpk1_s5.MD5_install.txt
