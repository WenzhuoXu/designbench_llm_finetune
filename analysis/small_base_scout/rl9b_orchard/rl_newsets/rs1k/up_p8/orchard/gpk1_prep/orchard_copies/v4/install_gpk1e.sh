#!/bin/bash
# install_gpk1e.sh UPLOAD_DIR [entries]: rollout cache in a thread (coordinator 12-23). New files only, temp + mv, no CR.
#   without "entries": $R9/impl_gpk1e = $R9/impl_gpk1d + UPLOAD_DIR/impl_gpk1e/dopt_rl/trainer_gpk1.py, MD5SUMS;
#                      $R9/gpk1_s7 = body (98ze1_gpk1e_9b, run dir gpk1c2), SPEC.env, START.env, REFS_gpk1.env, MD5_stage.txt
#   with "entries":    stage 98ze1_gpk1e_9b.sh (from 98ze2's entry) -- at the job boundary 193954 -> 194452 only
set -euo pipefail
U=${1:?UPLOAD_DIR}
W=/project/community/wxu2; R9=$W/dopt_b1_9b; ST=$W/dopt_sft/stages
if [ "${2:-}" = entries ]; then
  [ ! -e $ST/98ze1_gpk1e_9b.sh ] || { echo "exists"; exit 2; }
  [ -d $R9/impl_gpk1e ] && [ -d $R9/gpk1_s7 ] || { echo "impl_gpk1e / gpk1_s7 not installed"; exit 2; }
  mkdir -p $U/stage_entries
  sed -e 's|^ME=98ze2_gpk1d_9b$|ME=98ze1_gpk1e_9b|' -e 's|\$R9/gpk1_s6|$R9/gpk1_s7|g' \
      -e '2s|^.*$|# 98ze1_gpk1e_9b: gpk1c2 resumed at the job boundary with impl_gpk1e (rollout cache in a thread; body in gpk1_s7)|' \
      $ST/98ze2_gpk1d_9b.sh > $U/stage_entries/98ze1_gpk1e_9b.sh
  grep -q '^ME=98ze1_gpk1e_9b$' $U/stage_entries/98ze1_gpk1e_9b.sh && grep -q 'R9/gpk1_s7' $U/stage_entries/98ze1_gpk1e_9b.sh
  ! grep -q 'gpk1_s6\|ME=98ze2' $U/stage_entries/98ze1_gpk1e_9b.sh
  bash -n $U/stage_entries/98ze1_gpk1e_9b.sh
  cp $U/stage_entries/98ze1_gpk1e_9b.sh $ST/.98ze1_gpk1e_9b.sh.tmp && chmod 755 $ST/.98ze1_gpk1e_9b.sh.tmp && mv $ST/.98ze1_gpk1e_9b.sh.tmp $ST/98ze1_gpk1e_9b.sh
  md5sum $ST/98ze1_gpk1e_9b.sh | tee -a $R9/gpk1_s7.MD5_install.txt
  LC_ALL=C ls $ST | grep -v '\.done$' | tail -5
  exit 0
fi
for d in $R9/impl_gpk1e $R9/gpk1_s7; do [ ! -e $d ] || { echo "exists: $d"; exit 2; }; done
if grep -rlI $'\r' $U; then echo "CR characters in the upload"; exit 2; fi
rm -rf $R9/impl_gpk1e.tmp
cp -a $R9/impl_gpk1d $R9/impl_gpk1e.tmp
find $R9/impl_gpk1e.tmp -name __pycache__ -prune -exec rm -rf {} +
cp $U/impl_gpk1e/dopt_rl/trainer_gpk1.py $R9/impl_gpk1e.tmp/dopt_rl/
$W/envs/verl/bin/python -m py_compile $R9/impl_gpk1e.tmp/dopt_rl/trainer_gpk1.py
find $R9/impl_gpk1e.tmp -name __pycache__ -prune -exec rm -rf {} +
(cd $R9/impl_gpk1e.tmp && rm -f MD5SUMS && find . -type f ! -name 'MD5SUMS*' -printf '%P\n' | sort | xargs md5sum > ../impl_gpk1e.MD5SUMS.tmp && mv ../impl_gpk1e.MD5SUMS.tmp MD5SUMS)
(cd $R9/impl_gpk1e.tmp && md5sum -c --quiet MD5SUMS)
mv $R9/impl_gpk1e.tmp $R9/impl_gpk1e
rm -rf $R9/gpk1_s7.tmp; mkdir -p $R9/gpk1_s7.tmp
cp $U/gpk1_s7/{run_98z_gpk1.sh,SPEC.env,START.env,REFS_gpk1.env} $R9/gpk1_s7.tmp/
(cd $R9/gpk1_s7.tmp && md5sum run_98z_gpk1.sh SPEC.env START.env > MD5_stage.txt)
bash -n $R9/gpk1_s7.tmp/run_98z_gpk1.sh
mv $R9/gpk1_s7.tmp $R9/gpk1_s7
{ echo "# install_gpk1e.sh $(date '+%F %T')"; md5sum $R9/impl_gpk1e/MD5SUMS $R9/impl_gpk1e/dopt_rl/trainer_gpk1.py $R9/gpk1_s7/*; } > $R9/gpk1_s7.MD5_install.txt
cat $R9/gpk1_s7.MD5_install.txt
