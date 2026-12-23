#!/bin/bash
# install_gpk1h.sh UPLOAD_DIR [entry]: gpk1g resumed at the job boundary 193954 -> 194452 with the T1pub operator runs' slots
# shared by remaining solves (t1tree.py). New files only, temp + mv, no CR.
#   without "entry": $R9/impl_gpk1h = $R9/impl_gpk1g + UPLOAD_DIR/impl_gpk1h/dopt_rl/t1tree.py, MD5SUMS; $R9/gpk1_s10 = body
#   with "entry":    stage 98zg1_gpk1h_9b.sh (from 98zh's entry); it sorts before 98zh_gpk1g_9b, so the next job resumes gpk1g with it
set -euo pipefail
U=${1:?UPLOAD_DIR}
W=/project/community/wxu2; R9=$W/dopt_b1_9b; ST=$W/dopt_sft/stages; E=98zg1_gpk1h_9b.sh
if [ "${2:-}" = entry ]; then
  [ ! -e $ST/$E ] || { echo "exists: $E"; exit 2; }
  [ -d $R9/impl_gpk1h ] && [ -d $R9/gpk1_s10 ] || { echo "impl_gpk1h / gpk1_s10 not installed"; exit 2; }
  mkdir -p $U/stage_entries
  sed -e 's|^ME=98zh_gpk1g_9b$|ME=98zg1_gpk1h_9b|' -e 's|\$R9/gpk1_s9|$R9/gpk1_s10|g' \
      -e '2s|^.*$|# 98zg1_gpk1h_9b: gpk1g resumed at the job boundary with impl_gpk1h (body in gpk1_s10, run dir gpk1g)|' $ST/98zh_gpk1g_9b.sh > $U/stage_entries/$E
  grep -q '^ME=98zg1_gpk1h_9b$' $U/stage_entries/$E && grep -q 'R9/gpk1_s10' $U/stage_entries/$E
  ! grep -q 'gpk1_s9\|ME=98zh' $U/stage_entries/$E
  bash -n $U/stage_entries/$E
  cp $U/stage_entries/$E $ST/.$E.tmp && chmod 755 $ST/.$E.tmp && mv $ST/.$E.tmp $ST/$E
  md5sum $ST/$E | tee -a $R9/gpk1_s10.MD5_install.txt
  ls $ST/*.sh | sort | tail -6
  exit 0
fi
for d in $R9/impl_gpk1h $R9/gpk1_s10; do [ ! -e $d ] || { echo "exists: $d"; exit 2; }; done
if grep -rlI $'\r' $U; then echo "CR characters in the upload"; exit 2; fi
rm -rf $R9/impl_gpk1h.tmp
cp -a $R9/impl_gpk1g $R9/impl_gpk1h.tmp
find $R9/impl_gpk1h.tmp -name __pycache__ -prune -exec rm -rf {} +
cp $U/impl_gpk1h/dopt_rl/t1tree.py $R9/impl_gpk1h.tmp/dopt_rl/
$W/dopt/solvers/bin/python_pinned -m py_compile $R9/impl_gpk1h.tmp/dopt_rl/t1tree.py
find $R9/impl_gpk1h.tmp -name __pycache__ -prune -exec rm -rf {} +
(cd $R9/impl_gpk1h.tmp && rm -f MD5SUMS && find . -type f ! -name 'MD5SUMS*' -printf '%P\n' | sort | xargs md5sum > ../impl_gpk1h.MD5SUMS.tmp && mv ../impl_gpk1h.MD5SUMS.tmp MD5SUMS)
(cd $R9/impl_gpk1h.tmp && md5sum -c --quiet MD5SUMS)
mv $R9/impl_gpk1h.tmp $R9/impl_gpk1h
rm -rf $R9/gpk1_s10.tmp; mkdir -p $R9/gpk1_s10.tmp
cp $U/gpk1_s10/{run_98z_gpk1.sh,SPEC.env,START.env,REFS_gpk1.env} $R9/gpk1_s10.tmp/
(cd $R9/gpk1_s10.tmp && md5sum run_98z_gpk1.sh SPEC.env START.env > MD5_stage.txt)
bash -n $R9/gpk1_s10.tmp/run_98z_gpk1.sh
mv $R9/gpk1_s10.tmp $R9/gpk1_s10
{ echo "# install_gpk1h.sh $(date '+%F %T')"; md5sum $R9/impl_gpk1h/MD5SUMS $R9/impl_gpk1h/dopt_rl/t1tree.py $R9/gpk1_s10/*; } > $R9/gpk1_s10.MD5_install.txt
cat $R9/gpk1_s10.MD5_install.txt
