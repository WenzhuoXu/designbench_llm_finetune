#!/bin/bash
# install_gpk1t.sh UPLOAD_DIR: gpk1 training and evaluation with the guided replies of 12-23 08:10 (new files only, temp + mv, no CR):
#   $R9/impl_gpk1b = a copy of $R9/impl_gpk1 with UPLOAD_DIR/impl_gpk1b/** laid over it (pool_gpk1: 2 replies drawn at random per
#                    visit; trainer_gpk1: rho_g = 1), MD5SUMS of every file
#   $R9/gpk1_s3    = run_98z_gpk1.sh (ME 98z8_gpk1b_9b, bridge3s, pool_gpk1b, run dir gpk1b), SPEC.env, START.env, eval_gpk1.sh,
#                    readouts_gpk1.sh, REFS_gpk1.env (run dir gpk1b, output gpk1b_eval), MD5_stage.txt, MD5SUMS_evalgpk1
#   stages         98z8_gpk1b_9b.sh, 98z9_evalgpk1b_9b.sh (made here from 98z5's entry: gpk1b, gpk1b_eval, gpk1_s3)
# then gpk1_coll3/STOP (the filler 98za ends).
set -euo pipefail
U=${1:?UPLOAD_DIR}
W=/project/community/wxu2; R9=$W/dopt_b1_9b; ST=$W/dopt_sft/stages
for d in $R9/impl_gpk1b $R9/gpk1_s3 $ST/98z8_gpk1b_9b.sh $ST/98z9_evalgpk1b_9b.sh; do [ ! -e $d ] || { echo "exists: $d"; exit 2; }; done
if grep -rlI $'\r' $U; then echo "CR characters in the upload"; exit 2; fi
rm -rf $R9/impl_gpk1b.tmp
cp -a $R9/impl_gpk1 $R9/impl_gpk1b.tmp
find $R9/impl_gpk1b.tmp -name __pycache__ -prune -exec rm -rf {} +
cp -r $U/impl_gpk1b/. $R9/impl_gpk1b.tmp/
(cd $R9/impl_gpk1b.tmp && rm -f MD5SUMS && find . -type f ! -name 'MD5SUMS*' -printf '%P\n' | sort | xargs md5sum > ../impl_gpk1b.MD5SUMS.tmp && mv ../impl_gpk1b.MD5SUMS.tmp MD5SUMS)
$W/envs/verl/bin/python -m py_compile $R9/impl_gpk1b.tmp/dopt_rl/{trainer_gpk1,pool_gpk1}.py
find $R9/impl_gpk1b.tmp -name __pycache__ -prune -exec rm -rf {} +
(cd $R9/impl_gpk1b.tmp && md5sum -c --quiet MD5SUMS)
mv $R9/impl_gpk1b.tmp $R9/impl_gpk1b
rm -rf $R9/gpk1_s3.tmp; mkdir -p $R9/gpk1_s3.tmp
cp $U/gpk1_s3/{run_98z_gpk1.sh,SPEC.env,START.env,REFS_gpk1.env,eval_gpk1.sh,readouts_gpk1.sh} $R9/gpk1_s3.tmp/
(cd $R9/gpk1_s3.tmp && md5sum run_98z_gpk1.sh SPEC.env START.env > MD5_stage.txt && md5sum eval_gpk1.sh readouts_gpk1.sh REFS_gpk1.env > MD5SUMS_evalgpk1)
for f in run_98z_gpk1.sh eval_gpk1.sh readouts_gpk1.sh; do bash -n $R9/gpk1_s3.tmp/$f; done
mv $R9/gpk1_s3.tmp $R9/gpk1_s3
sed -e 's|^ME=98z5_evalgpk1_9b$|ME=98z9_evalgpk1b_9b|' -e 's|EVD=\$R9/gpk1_eval;|EVD=$R9/gpk1b_eval;|' -e 's|I5=\$R9/gpk1_s;|I5=$R9/gpk1_s3;|' \
    -e 's|\$R9/gpk1/DONE|$R9/gpk1b/DONE|g' -e 's|stage 98z4_gpk1_9b has not finished (gpk1/ABORTED or HOLD)|stage 98z8_gpk1b_9b has not finished (gpk1b/ABORTED or HOLD)|' \
    -e 's|gpk1_eval/|gpk1b_eval/|g' -e '2s|^# 98z5_evalgpk1_9b ([^)]*) |# 98z9_evalgpk1b_9b (evaluation of gpk1b, the guided replies of 12-23 08:10) |' \
    $ST/98z5_evalgpk1_9b.sh > $U/stage_entries/98z9_evalgpk1b_9b.sh
grep -q '^ME=98z9_evalgpk1b_9b$' $U/stage_entries/98z9_evalgpk1b_9b.sh
grep -q 'EVD=$R9/gpk1b_eval;' $U/stage_entries/98z9_evalgpk1b_9b.sh
grep -q 'I5=$R9/gpk1_s3;' $U/stage_entries/98z9_evalgpk1b_9b.sh
grep -q '$R9/gpk1b/DONE' $U/stage_entries/98z9_evalgpk1b_9b.sh
for e in 98z8_gpk1b_9b.sh 98z9_evalgpk1b_9b.sh; do
  bash -n $U/stage_entries/$e
  cp $U/stage_entries/$e $ST/.$e.tmp && chmod 755 $ST/.$e.tmp && mv $ST/.$e.tmp $ST/$e
done
{ echo "# install_gpk1t.sh $(date '+%F %T')"; md5sum $R9/impl_gpk1b/MD5SUMS $R9/impl_gpk1b/dopt_rl/{pool_gpk1,trainer_gpk1}.py $R9/gpk1_s3/* $ST/98z8_gpk1b_9b.sh $ST/98z9_evalgpk1b_9b.sh; } > $R9/gpk1_s3.MD5_install.txt
cat $R9/gpk1_s3.MD5_install.txt
date > $R9/gpk1_coll3/STOP             # ends the filler 98za, so the chain starts 98z8 at its next scan
LC_ALL=C ls $ST | grep -v '\.done$' | tail -5
