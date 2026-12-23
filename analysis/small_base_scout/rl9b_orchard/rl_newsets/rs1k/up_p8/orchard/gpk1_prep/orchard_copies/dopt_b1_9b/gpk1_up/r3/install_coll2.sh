#!/bin/bash
# install the 27B Stream 2 filler again as 98z6_gpk1coll2_27b (12-23 ~08:00: GPUs idle while gpk1's training waits for the
# coordinator's answer on the empty T1pub|improve bridge cell). New files only, temp name + mv, no CR:
#   $R9/gpk1_coll2/run_gpk1c_orch.sh = gpk1_coll/run_gpk1c_orch.sh with X=gpk1_coll2 (own STOP / CEILING) and ME=98z6_gpk1coll2_27b;
#   same output sgo1_coll/s13 (every start with DONE.json is skipped), same 10 h ceiling; ended by gpk1_coll2/STOP.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; ST=$W/dopt_sft/stages; X=$R9/gpk1_coll2; E=98z6_gpk1coll2_27b.sh
for d in $X $ST/$E; do [ ! -e $d ] || { echo "exists: $d"; exit 2; }; done
rm -rf $X.tmp; mkdir -p $X.tmp
sed -e 's|X=\$R9/gpk1_coll;|X=$R9/gpk1_coll2;|' -e 's|ME=98y4a_gpk1coll_27b|ME=98z6_gpk1coll2_27b|' \
    -e '2s|^|# (gpk1_coll2: second run of the filler as 98z6_gpk1coll2_27b, stop file gpk1_coll2/STOP)\n|' \
    $R9/gpk1_coll/run_gpk1c_orch.sh > $X.tmp/run_gpk1c_orch.sh
grep -q 'X=$R9/gpk1_coll2;' $X.tmp/run_gpk1c_orch.sh; grep -q '^CHAIN_DIR=.*ME=98z6_gpk1coll2_27b' $X.tmp/run_gpk1c_orch.sh
! grep -n 'gpk1_coll/\|gpk1_coll;' $X.tmp/run_gpk1c_orch.sh | grep -v '^[0-9]*:#'
bash -n $X.tmp/run_gpk1c_orch.sh
( cd $X.tmp && md5sum run_gpk1c_orch.sh > MD5_stage.txt )
mv $X.tmp $X
sed -e 's|ME=98y4a_gpk1coll_27b|ME=98z6_gpk1coll2_27b|' -e 's|X=\$R9/gpk1_coll\b|X=$R9/gpk1_coll2|g' -e 's|gpk1_coll/STOP|gpk1_coll2/STOP|g' \
    -e 's|gpk1_coll fails|gpk1_coll2 fails|' -e '2s|^# 98y4a_gpk1coll_27b|# 98z6_gpk1coll2_27b (second run of 98y4a_gpk1coll_27b)|' \
    $ST/98y4a_gpk1coll_27b.sh > $ST/.$E.tmp
grep -q 'X=$R9/gpk1_coll2' $ST/.$E.tmp; bash -n $ST/.$E.tmp; ! grep -lI $'\r' $ST/.$E.tmp $X/run_gpk1c_orch.sh
chmod 755 $ST/.$E.tmp && mv $ST/.$E.tmp $ST/$E
md5sum $X/run_gpk1c_orch.sh $ST/$E | tee $X/MD5_install.txt
grep -n "X=\|ME=" $ST/$E | head -4
