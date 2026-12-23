#!/bin/bash
# install_gpk1d.sh UPLOAD_DIR: the gpk1c2 -> gpk1d switch (coordinator 12-23 after update 1). New files only, temp + mv, no CR.
#   $R9/impl_gpk1d = $R9/impl_gpk1c + UPLOAD_DIR/impl_gpk1d/** (agent_loop.py, harness_worker.py, sgo_defer.py, configs with
#                    DOPT_GPK_SGO_DEFER=1), MD5SUMS; $R9/gpk1_s6 = body (98ze2_gpk1d_9b, run dir gpk1c2), SPEC.env, START.env,
#                    REFS_gpk1.env, MD5_stage.txt; stage 98ze2_gpk1d_9b.sh (from 98ze's entry; sorts after 98ze, before 98zf)
set -euo pipefail
U=${1:?UPLOAD_DIR}
W=/project/community/wxu2; R9=$W/dopt_b1_9b; ST=$W/dopt_sft/stages
for d in $R9/impl_gpk1d $R9/gpk1_s6 $ST/98ze2_gpk1d_9b.sh; do [ ! -e $d ] || { echo "exists: $d"; exit 2; }; done
if grep -rlI $'\r' $U; then echo "CR characters in the upload"; exit 2; fi
rm -rf $R9/impl_gpk1d.tmp
cp -a $R9/impl_gpk1c $R9/impl_gpk1d.tmp
find $R9/impl_gpk1d.tmp -name __pycache__ -prune -exec rm -rf {} +
cp -r $U/impl_gpk1d/. $R9/impl_gpk1d.tmp/
$W/envs/verl/bin/python -m py_compile $R9/impl_gpk1d.tmp/dopt_rl/agent_loop.py
$W/dopt/solvers/bin/python_pinned -m py_compile $R9/impl_gpk1d.tmp/dopt_rl/harness_worker.py $R9/impl_gpk1d.tmp/dopt_rl/sgo_defer.py
find $R9/impl_gpk1d.tmp -name __pycache__ -prune -exec rm -rf {} +
(cd $R9/impl_gpk1d.tmp && rm -f MD5SUMS && find . -type f ! -name 'MD5SUMS*' -printf '%P\n' | sort | xargs md5sum > ../impl_gpk1d.MD5SUMS.tmp && mv ../impl_gpk1d.MD5SUMS.tmp MD5SUMS)
(cd $R9/impl_gpk1d.tmp && md5sum -c --quiet MD5SUMS)
mv $R9/impl_gpk1d.tmp $R9/impl_gpk1d
rm -rf $R9/gpk1_s6.tmp; mkdir -p $R9/gpk1_s6.tmp
cp $U/gpk1_s6/{run_98z_gpk1.sh,SPEC.env,START.env,REFS_gpk1.env} $R9/gpk1_s6.tmp/
(cd $R9/gpk1_s6.tmp && md5sum run_98z_gpk1.sh SPEC.env START.env > MD5_stage.txt)
bash -n $R9/gpk1_s6.tmp/run_98z_gpk1.sh
mv $R9/gpk1_s6.tmp $R9/gpk1_s6
mkdir -p $U/stage_entries
sed -e 's|^ME=98ze_gpk1c2_9b$|ME=98ze2_gpk1d_9b|' -e 's|\$R9/gpk1_s5|$R9/gpk1_s6|g' \
    -e '2s|^.*$|# 98ze2_gpk1d_9b: gpk1c2 resumed after update 1 with impl_gpk1d (sgo1 values leave the rollout; body in gpk1_s6, run dir gpk1c2)|' \
    $ST/98ze_gpk1c2_9b.sh > $U/stage_entries/98ze2_gpk1d_9b.sh
grep -q '^ME=98ze2_gpk1d_9b$' $U/stage_entries/98ze2_gpk1d_9b.sh && grep -q 'R9/gpk1_s6' $U/stage_entries/98ze2_gpk1d_9b.sh
! grep -q 'gpk1_s5\|ME=98ze_' $U/stage_entries/98ze2_gpk1d_9b.sh
bash -n $U/stage_entries/98ze2_gpk1d_9b.sh
cp $U/stage_entries/98ze2_gpk1d_9b.sh $ST/.98ze2_gpk1d_9b.sh.tmp && chmod 755 $ST/.98ze2_gpk1d_9b.sh.tmp && mv $ST/.98ze2_gpk1d_9b.sh.tmp $ST/98ze2_gpk1d_9b.sh
{ echo "# install_gpk1d.sh $(date '+%F %T')"; md5sum $R9/impl_gpk1d/MD5SUMS $R9/impl_gpk1d/dopt_rl/{agent_loop,harness_worker,sgo_defer}.py $R9/impl_gpk1d/configs/b1_9b_gpk1.yaml $R9/gpk1_s6/* $ST/98ze2_gpk1d_9b.sh; } > $R9/gpk1_s6.MD5_install.txt
cat $R9/gpk1_s6.MD5_install.txt
LC_ALL=C ls $ST | grep -v '\.done$' | tail -4
