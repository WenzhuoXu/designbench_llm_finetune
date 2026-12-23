#!/bin/bash
# install_gpk1.sh UPLOAD_DIR: installs path stage 14's training and evaluation (new files only, temp name + mv):
#   $R9/impl_gpk1   = a copy of $R9/impl_sgo1L2 with UPLOAD_DIR/impl_gpk1/** laid over it, MD5SUMS of every file
#   $R9/gpk1_s      = UPLOAD_DIR/gpk1_s (run_98z_gpk1.sh, SPEC.env, START.env, REFS_gpk1.env, eval_gpk1.sh,
#                     readouts_gpk1.sh) with MD5_stage.txt and MD5SUMS_evalgpk1
#   stages          98z1_gpk1_9b.sh, 98z2_evalgpk1_9b.sh
# Refuses to overwrite an existing impl_gpk1 / gpk1_s / stage file. No CR characters are accepted.
set -euo pipefail
U=${1:?UPLOAD_DIR}
W=/project/community/wxu2; R9=$W/dopt_b1_9b; ST=$W/dopt_sft/stages
for d in $R9/impl_gpk1 $R9/gpk1_s $ST/98z1_gpk1_9b.sh $ST/98z2_evalgpk1_9b.sh; do [ ! -e $d ] || { echo "exists: $d"; exit 2; }; done
! grep -rlI $'\r' $U/impl_gpk1 $U/gpk1_s $U/stage_entries || { echo "CR characters in the upload"; exit 2; }
rm -rf $R9/impl_gpk1.tmp
cp -a $R9/impl_sgo1L2 $R9/impl_gpk1.tmp
find $R9/impl_gpk1.tmp -name __pycache__ -prune -exec rm -rf {} +
cp -r $U/impl_gpk1/. $R9/impl_gpk1.tmp/
(cd $R9/impl_gpk1.tmp && rm -f MD5SUMS && find . -type f ! -name 'MD5SUMS*' -printf '%P\n' | sort | xargs md5sum > MD5SUMS.tmp && mv MD5SUMS.tmp MD5SUMS)
$W/envs/verl/bin/python -m py_compile $R9/impl_gpk1.tmp/dopt_rl/{trainer_gpk1,pool_gpk1,agent_loop,harness_worker,sgo_value}.py
find $R9/impl_gpk1.tmp -name __pycache__ -prune -exec rm -rf {} +
(cd $R9/impl_gpk1.tmp && md5sum -c --quiet MD5SUMS)
mv $R9/impl_gpk1.tmp $R9/impl_gpk1
rm -rf $R9/gpk1_s.tmp; mkdir -p $R9/gpk1_s.tmp
cp $U/gpk1_s/{run_98z_gpk1.sh,SPEC.env,START.env,REFS_gpk1.env,eval_gpk1.sh,readouts_gpk1.sh} $R9/gpk1_s.tmp/
(cd $R9/gpk1_s.tmp && md5sum run_98z_gpk1.sh SPEC.env START.env > MD5_stage.txt && md5sum eval_gpk1.sh readouts_gpk1.sh REFS_gpk1.env > MD5SUMS_evalgpk1)
for f in run_98z_gpk1.sh eval_gpk1.sh readouts_gpk1.sh; do bash -n $R9/gpk1_s.tmp/$f; done
mv $R9/gpk1_s.tmp $R9/gpk1_s
for e in 98z1_gpk1_9b.sh 98z2_evalgpk1_9b.sh; do
  bash -n $U/stage_entries/$e
  cp $U/stage_entries/$e $ST/.$e.tmp && mv $ST/.$e.tmp $ST/$e
done
{ echo "# install_gpk1.sh $(date '+%F %T')"; md5sum $R9/impl_gpk1/MD5SUMS $R9/gpk1_s/* $ST/98z1_gpk1_9b.sh $ST/98z2_evalgpk1_9b.sh; } > $R9/gpk1_s.MD5_install.txt
echo "installed: impl_gpk1 ($(wc -l < $R9/impl_gpk1/MD5SUMS) files), gpk1_s, stages 98z1_gpk1_9b.sh 98z2_evalgpk1_9b.sh"
ls $ST | grep -v '\.done$' | tail -8
