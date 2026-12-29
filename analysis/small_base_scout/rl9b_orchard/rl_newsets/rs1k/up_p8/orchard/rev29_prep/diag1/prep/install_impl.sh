#!/bin/bash
# install_impl.sh SRC DEST: DEST = impl_tlc17c (copied whole) + the diag1 modules, configs and launcher + the lines in harness_worker.py; MD5SUMS over every file.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; SRC=$1; D=$2; T=$D.tmp$$
[ ! -e $D ] || { echo "$D exists"; exit 1; }
(cd $R9/impl_tlc17c && md5sum -c --quiet MD5SUMS)
cp -r $R9/impl_tlc17c $T; find $T -name __pycache__ -type d -prune -exec rm -rf {} +; rm -f $T/MD5SUMS
for f in $(cd $SRC && find . -type f ! -name '.*' ! -name '*.pyc'); do
  [ ! -e $T/$f ] || { echo "$f would replace a file of impl_tlc17c"; exit 1; }
  ! grep -q $'\r' $SRC/$f || { echo "$f holds CR"; exit 1; }
  cp $SRC/$f $T/$f
done
HW=$T/dopt_rl/harness_worker.py
[ $(grep -c '^from dopt_rl import tlc_level ' $HW) -eq 1 ] && [ $(grep -c '^        res\["tlc"\] = tlc_level.record(ep, o)$' $HW) -eq 1 ] || { echo "harness_worker.py: lines not found"; exit 1; }
sed -i '/^from dopt_rl import tlc_level /a from dopt_rl import t1s8_env                # noqa: F401  diag1: family T1s with one OP row a transistor, after t1s_env\nfrom dopt_rl import diag_level              # diag1: level of a design; registers reward_fn "diag1"' $HW
sed -i '/^        res\["tlc"\] = tlc_level.record(ep, o)$/a \    elif S.reward_name == "diag1":\n        res["tlc"] = diag_level.record(ep, o)' $HW
for f in $(cd $T && find . -name '*.py'); do python3 -c "import ast,sys; ast.parse(open(sys.argv[1], encoding='utf-8').read())" $T/$f; done
chmod +x $T/scripts/*.sh
(cd $T && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS)
mv $T $D; md5sum $D/MD5SUMS
