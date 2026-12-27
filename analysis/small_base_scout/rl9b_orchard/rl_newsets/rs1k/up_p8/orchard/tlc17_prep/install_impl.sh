#!/bin/bash
# install_impl.sh SRC DEST: DEST = impl_mpr1c (copied whole) + tlc17's new modules, configs and scripts; MD5SUMS over every file.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; SRC=$1; D=$2; T=$D.tmp$$
[ ! -e $D ] || { echo "$D exists"; exit 1; }
(cd $R9/impl_mpr1c && md5sum -c --quiet MD5SUMS)
cp -r $R9/impl_mpr1c $T; find $T -name __pycache__ -type d -prune -exec rm -rf {} +; rm -f $T/MD5SUMS
for f in $(cd $SRC && find . -type f ! -name '.*'); do
  [ ! -e $T/$f ] || { echo "$f would replace a file of impl_mpr1c"; exit 1; }
  ! grep -q $'\r' $SRC/$f || { echo "$f holds CR"; exit 1; }
  cp $SRC/$f $T/$f
done
HW=$T/dopt_rl/harness_worker.py     # the one file of impl_mpr1c that gains a line: family T1s registers with the harness on import
[ $(grep -c '^from dopt_rl import pkval ' $HW) -eq 1 ] || { echo "harness_worker.py: import line not found"; exit 1; }
sed -i '/^from dopt_rl import pkval /a from dopt_rl import t1s_env                 # noqa: F401  rev16: registers family T1s' $HW
sed -i '/^from dopt_rl import t1s_env /a from dopt_rl import tlc_level               # tlc17: level of a design; registers reward_fn "tlc17"' $HW
[ $(grep -c '^    if pending:$' $HW) -ge 1 ] && [ $(grep -c '"node": nid, "lin": bool(nid is not None and nid in S.lineage), "c_abs": int(ep.calls)}$' $HW) -eq 1 ] || { echo "harness_worker.py: op_step result line not found"; exit 1; }
sed -i '/"node": nid, "lin": bool(nid is not None and nid in S.lineage), "c_abs": int(ep.calls)}$/a \    if S.reward_name == "tlc17":\n        res["tlc"] = tlc_level.record(ep, o)' $HW
chmod +x $T/scripts/*.sh
(cd $T && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS)
mv $T $D; md5sum $D/MD5SUMS
