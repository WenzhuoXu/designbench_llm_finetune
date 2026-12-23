#!/bin/bash
# install_gpk1g.sh UPLOAD_DIR [entries]: gpk1 restarted from step 0 in pkb1's own utilities and pkb1's scale (coordinator 12-23).
# New files only, temp + mv, no CR.
#   without "entries": $R9/impl_gpk1g = $R9/impl_gpk1f + UPLOAD_DIR/impl_gpk1g/dopt_rl/{agent_loop,sgo_value,sgo_defer,
#                      trainer_gpk1}.py + configs/s_table_gpk1g.json, MD5SUMS; $R9/gpk1_s9 = body (98zh_gpk1g_9b, run dir gpk1g),
#                      SPEC.env, START.env, REFS_gpk1.env, MD5_stage.txt, and eval_gpk1.sh / readouts_gpk1.sh = gpk1_s5's with
#                      gpk1c2 -> gpk1g, gpk1_s5 -> gpk1_s9 (MD5SUMS_evalgpk1)
#   with "entries":    stages 98zh_gpk1g_9b.sh (from 98ze2's entry) and 98zi_evalgpk1g_9b.sh (from 98zf's entry), training first
set -euo pipefail
U=${1:?UPLOAD_DIR}
W=/project/community/wxu2; R9=$W/dopt_b1_9b; ST=$W/dopt_sft/stages
if [ "${2:-}" = entries ]; then
  for e in 98zh_gpk1g_9b.sh 98zi_evalgpk1g_9b.sh; do [ ! -e $ST/$e ] || { echo "exists: $e"; exit 2; }; done
  [ -d $R9/impl_gpk1g ] && [ -d $R9/gpk1_s9 ] || { echo "impl_gpk1g / gpk1_s9 not installed"; exit 2; }
  [ ! -e $R9/gpk1g ] && [ ! -e $R9/gpk1g_eval ] || { echo "run dir gpk1g or gpk1g_eval exists"; exit 2; }
  mkdir -p $U/stage_entries
  sed -e 's|^ME=98ze2_gpk1d_9b$|ME=98zh_gpk1g_9b|' -e 's|\$R9/gpk1_s6|$R9/gpk1_s9|g' \
      -e '2s|^.*$|# 98zh_gpk1g_9b: gpk1 from step 0 in pkb1'"'"'s own utilities and scale (impl_gpk1g; body in gpk1_s9, run dir gpk1g)|' \
      $ST/98ze2_gpk1d_9b.sh > $U/stage_entries/98zh_gpk1g_9b.sh
  sed -e 's|gpk1c2|gpk1g|g' -e 's|gpk1_s5|gpk1_s9|g' -e 's|^ME=98zf_evalgpk1g_9b$|ME=98zi_evalgpk1g_9b|' \
      -e 's|98ze_gpk1g_9b|98zh_gpk1g_9b|g' -e 's|98zf_evalgpk1g_9b|98zi_evalgpk1g_9b|g' \
      $ST/98zf_evalgpk1c2_9b.sh > $U/stage_entries/98zi_evalgpk1g_9b.sh
  grep -q '^ME=98zh_gpk1g_9b$' $U/stage_entries/98zh_gpk1g_9b.sh && grep -q 'R9/gpk1_s9' $U/stage_entries/98zh_gpk1g_9b.sh
  ! grep -q 'gpk1_s6\|ME=98ze2' $U/stage_entries/98zh_gpk1g_9b.sh
  grep -q '^ME=98zi_evalgpk1g_9b$' $U/stage_entries/98zi_evalgpk1g_9b.sh && grep -q 'gpk1g/DONE' $U/stage_entries/98zi_evalgpk1g_9b.sh
  ! grep -q 'gpk1c2\|gpk1_s5\|98zf\|98ze_' $U/stage_entries/98zi_evalgpk1g_9b.sh
  for e in 98zh_gpk1g_9b.sh 98zi_evalgpk1g_9b.sh; do   # training first: an idle chain never sees the eval alone
    bash -n $U/stage_entries/$e
    cp $U/stage_entries/$e $ST/.$e.tmp && chmod 755 $ST/.$e.tmp && mv $ST/.$e.tmp $ST/$e
  done
  md5sum $ST/98zh_gpk1g_9b.sh $ST/98zi_evalgpk1g_9b.sh | tee -a $R9/gpk1_s9.MD5_install.txt
  LC_ALL=C ls $ST | grep -v '\.done$' | tail -5
  exit 0
fi
for d in $R9/impl_gpk1g $R9/gpk1_s9; do [ ! -e $d ] || { echo "exists: $d"; exit 2; }; done
if grep -rlI $'\r' $U; then echo "CR characters in the upload"; exit 2; fi
rm -rf $R9/impl_gpk1g.tmp
cp -a $R9/impl_gpk1f $R9/impl_gpk1g.tmp
find $R9/impl_gpk1g.tmp -name __pycache__ -prune -exec rm -rf {} +
cp $U/impl_gpk1g/dopt_rl/{agent_loop,sgo_value,sgo_defer,trainer_gpk1}.py $R9/impl_gpk1g.tmp/dopt_rl/
cp $U/impl_gpk1g/configs/s_table_gpk1g.json $R9/impl_gpk1g.tmp/configs/
$W/envs/verl/bin/python -m py_compile $R9/impl_gpk1g.tmp/dopt_rl/trainer_gpk1.py $R9/impl_gpk1g.tmp/dopt_rl/agent_loop.py
$W/dopt/solvers/bin/python_pinned -m py_compile $R9/impl_gpk1g.tmp/dopt_rl/sgo_value.py $R9/impl_gpk1g.tmp/dopt_rl/sgo_defer.py
$W/dopt/solvers/bin/python_pinned -c "import json; t = json.load(open('$R9/impl_gpk1g.tmp/configs/s_table_gpk1g.json')); assert len(t['s']) == 8 and t['fallback_d0'] == ['T1pub_Qu2017_AZC'], t['s']"
find $R9/impl_gpk1g.tmp -name __pycache__ -prune -exec rm -rf {} +
(cd $R9/impl_gpk1g.tmp && rm -f MD5SUMS && find . -type f ! -name 'MD5SUMS*' -printf '%P\n' | sort | xargs md5sum > ../impl_gpk1g.MD5SUMS.tmp && mv ../impl_gpk1g.MD5SUMS.tmp MD5SUMS)
(cd $R9/impl_gpk1g.tmp && md5sum -c --quiet MD5SUMS)
mv $R9/impl_gpk1g.tmp $R9/impl_gpk1g
rm -rf $R9/gpk1_s9.tmp; mkdir -p $R9/gpk1_s9.tmp
cp $U/gpk1_s9/{run_98z_gpk1.sh,SPEC.env,START.env,REFS_gpk1.env} $R9/gpk1_s9.tmp/
for f in eval_gpk1.sh readouts_gpk1.sh; do
  sed -e 's|gpk1c2|gpk1g|g' -e 's|gpk1_s5|gpk1_s9|g' $R9/gpk1_s5/$f > $R9/gpk1_s9.tmp/$f
  ! grep -q 'gpk1c2\|gpk1_s5' $R9/gpk1_s9.tmp/$f
  bash -n $R9/gpk1_s9.tmp/$f
done
cmp -s $R9/gpk1_s5/REFS_gpk1.env $R9/gpk1_s9.tmp/REFS_gpk1.env || { echo "REFS_gpk1.env differs from gpk1_s5's"; exit 2; }
(cd $R9/gpk1_s9.tmp && md5sum run_98z_gpk1.sh SPEC.env START.env > MD5_stage.txt && md5sum eval_gpk1.sh readouts_gpk1.sh REFS_gpk1.env > MD5SUMS_evalgpk1)
bash -n $R9/gpk1_s9.tmp/run_98z_gpk1.sh
mv $R9/gpk1_s9.tmp $R9/gpk1_s9
{ echo "# install_gpk1g.sh $(date '+%F %T')"; md5sum $R9/impl_gpk1g/MD5SUMS $R9/impl_gpk1g/dopt_rl/{agent_loop,sgo_value,sgo_defer,trainer_gpk1}.py $R9/impl_gpk1g/configs/s_table_gpk1g.json $R9/gpk1_s9/*; } > $R9/gpk1_s9.MD5_install.txt
cat $R9/gpk1_s9.MD5_install.txt
