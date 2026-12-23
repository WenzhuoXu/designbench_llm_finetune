#!/bin/bash
# install the gpk1 filler stage 98y4a_gpk1coll_27b (new files only, temp name + mv, CR refused).
# gpk1_coll/: run_gpk1c_orch.sh, MD5_stage.txt (body + the sgo1 collector's MD5SUMS_s13c, which the body checks again);
# then stages/98y4a_gpk1coll_27b.sh. usage: install_gpk1c.sh UPLOAD_DIR
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; S=$W/dopt_sft/stages; X=$R9/gpk1_coll; U=$1
ST=98y4a_gpk1coll_27b.sh
[ ! -e $X ] || { echo "$X exists" >&2; exit 3; }
[ ! -e $S/$ST ] || { echo "$S/$ST exists" >&2; exit 3; }
grep -lI $'\r' $U/run_gpk1c_orch.sh $U/$ST && { echo "CR found" >&2; exit 4; }
bash -n $U/run_gpk1c_orch.sh && bash -n $U/$ST
( cd $R9/sgo1_coll/code && md5sum -c --quiet MD5SUMS_s13c )
mkdir -p $X.tmp
cp $U/run_gpk1c_orch.sh $X.tmp/run_gpk1c_orch.sh
( cd $X.tmp && md5sum run_gpk1c_orch.sh $R9/sgo1_coll/code/MD5SUMS_s13c > MD5_stage.txt )
mv $X.tmp $X
cp $U/$ST $S/.$ST.tmp && chmod 755 $S/.$ST.tmp && mv $S/.$ST.tmp $S/$ST
md5sum $S/$ST $X/run_gpk1c_orch.sh $X/MD5_stage.txt | tee $X/MD5_install.txt
LC_ALL=C ls $S | sed -n '/98y3/,$p'
