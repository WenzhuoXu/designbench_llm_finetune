#!/bin/bash
# install_gpk1i.sh UPLOAD_DIR [entry]: gpk1g resumed on the chain pool (STAGE14_T4I_GEMINI.md with the coordinator's gate). New files
# only, temp + mv, no CR.
#   without "entry": $R9/impl_gpk1i = $R9/impl_gpk1h + UPLOAD_DIR/impl_gpk1i/{dopt_rl/{agent_loop,pool_gpk1,trainer_gpk1}.py,
#                    configs/b1_9b_gpk1.yaml, scripts/gpk_stage_9b.sh}, MD5SUMS; $R9/gpk1_s11 = body, t4_split.py, SPEC / START
#   with "entry":    stage 98zg4_gpk1i_9b.sh (from 98zg1's entry); it sorts behind 98zg3_gpk1h_9b and before 98zh / 98zi
set -euo pipefail
U=${1:?UPLOAD_DIR}
W=/project/community/wxu2; R9=$W/dopt_b1_9b; ST=$W/dopt_sft/stages; E=98zg4_gpk1i_9b.sh
if [ "${2:-}" = entry ]; then
  [ ! -e $ST/$E ] || { echo "exists: $E"; exit 2; }
  [ -d $R9/impl_gpk1i ] && [ -d $R9/gpk1_s11 ] && [ -s $R9/pool_gpk1i/POOL_SHA1.txt ] || { echo "impl_gpk1i / gpk1_s11 / pool_gpk1i missing"; exit 2; }
  sed -e 's|^ME=98zg1_gpk1h_9b$|ME=98zg4_gpk1i_9b|' -e 's|\$R9/gpk1_s10|$R9/gpk1_s11|g' \
      -e '2s|^.*$|# 98zg4_gpk1i_9b: gpk1g resumed on the T4\|improve chain pool with impl_gpk1i (body in gpk1_s11, run dir gpk1g)|' $ST/98zg1_gpk1h_9b.sh > $ST/.$E.tmp
  grep -q '^ME=98zg4_gpk1i_9b$' $ST/.$E.tmp && grep -q '^X=$R9/gpk1_s11$' $ST/.$E.tmp
  ! grep -q 'gpk1_s10\|ME=98zg1' $ST/.$E.tmp
  bash -n $ST/.$E.tmp; chmod 755 $ST/.$E.tmp; mv $ST/.$E.tmp $ST/$E
  md5sum $ST/$E | tee -a $R9/gpk1_s11.MD5_install.txt
  ls $ST/*.sh | sort | tail -6
  exit 0
fi
for d in $R9/impl_gpk1i $R9/gpk1_s11; do [ ! -e $d ] || { echo "exists: $d"; exit 2; }; done
if grep -rlI $'\r' $U; then echo "CR characters in the upload"; exit 2; fi
T=$R9/impl_gpk1i.tmp
rm -rf $T; cp -a $R9/impl_gpk1h $T
cp $U/impl_gpk1i/dopt_rl/{agent_loop,pool_gpk1,trainer_gpk1}.py $T/dopt_rl/
cp $U/impl_gpk1i/configs/b1_9b_gpk1.yaml $T/configs/; cp $U/impl_gpk1i/scripts/gpk_stage_9b.sh $T/scripts/
$W/dopt/solvers/bin/python_pinned -m py_compile $T/dopt_rl/{agent_loop,pool_gpk1,trainer_gpk1}.py
bash -n $T/scripts/gpk_stage_9b.sh
find $T -name __pycache__ -prune -exec rm -rf {} +
(cd $T && rm -f MD5SUMS && find . -type f ! -name 'MD5SUMS*' -printf '%P\n' | sort | xargs md5sum > ../impl_gpk1i.MD5SUMS.tmp && mv ../impl_gpk1i.MD5SUMS.tmp MD5SUMS && md5sum -c --quiet MD5SUMS)
mv $T $R9/impl_gpk1i
S=$R9/gpk1_s11.tmp; rm -rf $S; mkdir -p $S
cp $U/gpk1_s11/{run_98z_gpk1.sh,t4_split.py,SPEC.env,START.env,REFS_gpk1.env} $S/
cmp $S/START.env $R9/gpk1_s10/START.env && cmp $S/SPEC.env $R9/gpk1_s10/SPEC.env
bash -n $S/run_98z_gpk1.sh
(cd $S && md5sum run_98z_gpk1.sh t4_split.py SPEC.env START.env > MD5_stage.txt)
mv $S $R9/gpk1_s11
{ echo "# install_gpk1i.sh $(date '+%F %T')"; md5sum $R9/impl_gpk1i/MD5SUMS $R9/impl_gpk1i/dopt_rl/{agent_loop,pool_gpk1,trainer_gpk1}.py $R9/impl_gpk1i/configs/b1_9b_gpk1.yaml $R9/impl_gpk1i/scripts/gpk_stage_9b.sh $R9/gpk1_s11/*; } | tee $R9/gpk1_s11.MD5_install.txt
