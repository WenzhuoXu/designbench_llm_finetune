#!/bin/bash
# install_gpk1c.sh UPLOAD_DIR [entries]: gpk1 training and evaluation, guided replies in their final form (new files only, temp + mv, no CR)
#   without "entries": $R9/impl_gpk1c = a copy of $R9/impl_gpk1 with UPLOAD_DIR/impl_gpk1c/** laid over it (trainer_gpk1: r_t clip,
#                      admission, J_K, half weight, retirement gate; pool_gpk1 + agent_loop: reply gid; configs: DOPT_GPK_REFLP),
#                      MD5SUMS of every file; $R9/gpk1_s4 = run_98z_gpk1.sh (ME 98zc_gpk1c_9b, bridge4, pool_gpk1c, run dir gpk1c),
#                      SPEC.env, START.env, eval_gpk1.sh, readouts_gpk1.sh, REFS_gpk1.env, MD5_stage.txt, MD5SUMS_evalgpk1
#   with "entries":    stages 98zc_gpk1c_9b.sh and 98zd_evalgpk1c_9b.sh (made here from 98z5's entry: gpk1c, gpk1c_eval, gpk1_s4)
set -euo pipefail
U=${1:?UPLOAD_DIR}
W=/project/community/wxu2; R9=$W/dopt_b1_9b; ST=$W/dopt_sft/stages
if [ "${2:-}" = entries ]; then
  for d in $ST/98zc_gpk1c_9b.sh $ST/98zd_evalgpk1c_9b.sh; do [ ! -e $d ] || { echo "exists: $d"; exit 2; }; done
  [ -d $R9/impl_gpk1c ] && [ -d $R9/gpk1_s4 ] || { echo "impl_gpk1c / gpk1_s4 not installed"; exit 2; }
  sed -e 's|^ME=98z5_evalgpk1_9b$|ME=98zd_evalgpk1c_9b|' -e 's|EVD=\$R9/gpk1_eval;|EVD=$R9/gpk1c_eval;|' -e 's|I5=\$R9/gpk1_s;|I5=$R9/gpk1_s4;|' \
      -e 's|\$R9/gpk1/DONE|$R9/gpk1c/DONE|g' -e 's|stage 98z4_gpk1_9b has not finished (gpk1/ABORTED or HOLD)|stage 98zc_gpk1c_9b has not finished (gpk1c/ABORTED or HOLD)|' \
      -e 's|gpk1_eval/|gpk1c_eval/|g' -e '2s|^# 98z5_evalgpk1_9b ([^)]*) |# 98zd_evalgpk1c_9b (evaluation of gpk1c, the guided replies in their final form) |' \
      $ST/98z5_evalgpk1_9b.sh > $U/stage_entries/98zd_evalgpk1c_9b.sh
  grep -q '^ME=98zd_evalgpk1c_9b$' $U/stage_entries/98zd_evalgpk1c_9b.sh
  grep -q 'EVD=$R9/gpk1c_eval;' $U/stage_entries/98zd_evalgpk1c_9b.sh
  grep -q 'I5=$R9/gpk1_s4;' $U/stage_entries/98zd_evalgpk1c_9b.sh
  grep -q '$R9/gpk1c/DONE' $U/stage_entries/98zd_evalgpk1c_9b.sh
  for e in 98zc_gpk1c_9b.sh 98zd_evalgpk1c_9b.sh; do
    bash -n $U/stage_entries/$e
    cp $U/stage_entries/$e $ST/.$e.tmp && chmod 755 $ST/.$e.tmp && mv $ST/.$e.tmp $ST/$e
  done
  md5sum $ST/98zc_gpk1c_9b.sh $ST/98zd_evalgpk1c_9b.sh | tee -a $R9/gpk1_s4.MD5_install.txt
  LC_ALL=C ls $ST | grep -v '\.done$' | tail -4
  exit 0
fi
for d in $R9/impl_gpk1c $R9/gpk1_s4; do [ ! -e $d ] || { echo "exists: $d"; exit 2; }; done
if grep -rlI $'\r' $U; then echo "CR characters in the upload"; exit 2; fi
rm -rf $R9/impl_gpk1c.tmp
cp -a $R9/impl_gpk1 $R9/impl_gpk1c.tmp
find $R9/impl_gpk1c.tmp -name __pycache__ -prune -exec rm -rf {} +
cp -r $U/impl_gpk1c/. $R9/impl_gpk1c.tmp/
$W/envs/verl/bin/python -m py_compile $R9/impl_gpk1c.tmp/dopt_rl/{trainer_gpk1,pool_gpk1,agent_loop}.py
find $R9/impl_gpk1c.tmp -name __pycache__ -prune -exec rm -rf {} +
(cd $R9/impl_gpk1c.tmp && rm -f MD5SUMS && find . -type f ! -name 'MD5SUMS*' -printf '%P\n' | sort | xargs md5sum > ../impl_gpk1c.MD5SUMS.tmp && mv ../impl_gpk1c.MD5SUMS.tmp MD5SUMS)
(cd $R9/impl_gpk1c.tmp && md5sum -c --quiet MD5SUMS)
mv $R9/impl_gpk1c.tmp $R9/impl_gpk1c
rm -rf $R9/gpk1_s4.tmp; mkdir -p $R9/gpk1_s4.tmp
cp $U/gpk1_s4/{run_98z_gpk1.sh,SPEC.env,START.env,REFS_gpk1.env,eval_gpk1.sh,readouts_gpk1.sh} $R9/gpk1_s4.tmp/
(cd $R9/gpk1_s4.tmp && md5sum run_98z_gpk1.sh SPEC.env START.env > MD5_stage.txt && md5sum eval_gpk1.sh readouts_gpk1.sh REFS_gpk1.env > MD5SUMS_evalgpk1)
for f in run_98z_gpk1.sh eval_gpk1.sh readouts_gpk1.sh; do bash -n $R9/gpk1_s4.tmp/$f; done
mv $R9/gpk1_s4.tmp $R9/gpk1_s4
{ echo "# install_gpk1c.sh $(date '+%F %T')"; md5sum $R9/impl_gpk1c/MD5SUMS $R9/impl_gpk1c/dopt_rl/{pool_gpk1,trainer_gpk1,agent_loop}.py $R9/impl_gpk1c/configs/b1_9b_gpk1.yaml $R9/gpk1_s4/*; } > $R9/gpk1_s4.MD5_install.txt
cat $R9/gpk1_s4.MD5_install.txt
