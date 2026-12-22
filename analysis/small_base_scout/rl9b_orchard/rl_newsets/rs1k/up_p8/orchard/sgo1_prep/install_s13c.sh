#!/bin/bash
# install the sgo1 collection stage 98wf_sgo1coll_27b (new files only, temp name + mv, CR refused).
# sgo1_coll/: run_s13c_orch.sh, code/s2_collect.py (copied unchanged from cbd1_s2/code), code/MD5SUMS_s13c (collector +
# starts list), MD5_stage.txt; then stages/98wf_sgo1coll_27b.sh.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; S=$W/dopt_sft/stages; G=$R9/sgo1_build; X=$R9/sgo1_coll; SC=$G/s13c
ST=98wf_sgo1coll_27b.sh
[ ! -e $X ] || { echo "$X exists" >&2; exit 3; }
[ ! -e $S/$ST ] || { echo "$S/$ST exists" >&2; exit 3; }
grep -lI $'\r' $G/run_s13c_orch.sh $G/stage_98wf_sgo1coll_27b.sh && { echo "CR found" >&2; exit 4; }
bash -n $G/run_s13c_orch.sh && bash -n $G/stage_98wf_sgo1coll_27b.sh
mkdir -p $X.tmp/code
cp $G/run_s13c_orch.sh $X.tmp/run_s13c_orch.sh
cp $R9/cbd1_s2/code/s2_collect.py $X.tmp/code/s2_collect.py
cmp $R9/cbd1_s2/code/s2_collect.py $X.tmp/code/s2_collect.py
( cd $X.tmp/code && md5sum s2_collect.py $SC/roots_s13.json $SC/roots_a.txt $SC/roots_b.txt > MD5SUMS_s13c )
( cd $X.tmp && md5sum run_s13c_orch.sh code/MD5SUMS_s13c > MD5_stage.txt )
mv $X.tmp $X
cp $G/stage_98wf_sgo1coll_27b.sh $S/.$ST.tmp && chmod 755 $S/.$ST.tmp && mv $S/.$ST.tmp $S/$ST
md5sum $S/$ST $X/run_s13c_orch.sh $X/code/MD5SUMS_s13c | tee $G/MD5_install_s13c.txt
LC_ALL=C.UTF-8 ls $S | sed -n '/98we/,$p'
