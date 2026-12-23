#!/bin/bash
# install the gpk1 bridge stage v3 98z7_gpk1b3_9b (new files only, temp name + mv, CR refused), then end the filler 98z6
# (gpk1_coll2/STOP), so the chain's next scan starts 98z7.
# usage: install_gpk1b3.sh UPLOAD_DIR (run_gpk1b3_orch.sh, 98z7_gpk1b3_9b.sh, code/{render_gpk1h,bridge_gen3,bridge_select3}.py)
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; S=$W/dopt_sft/stages; X=$R9/gpk1_bcode3; U=$1
ST=98z7_gpk1b3_9b.sh
FILES="render_gpk1h.py bridge_gen3.py bridge_select3.py"
[ ! -e $X ] || { echo "$X exists" >&2; exit 3; }
[ ! -e $S/$ST ] || { echo "$S/$ST exists" >&2; exit 3; }
if grep -lI $'\r' $U/run_gpk1b3_orch.sh $U/$ST $U/code/*.py; then echo "CR in the upload" >&2; exit 4; fi
bash -n $U/run_gpk1b3_orch.sh; bash -n $U/$ST
rm -rf $X.tmp; mkdir -p $X.tmp
cp $U/run_gpk1b3_orch.sh $X.tmp/
for f in $FILES; do cp $U/code/$f $X.tmp/; done
( cd $X.tmp && md5sum run_gpk1b3_orch.sh $FILES > MD5SUMS )
mv $X.tmp $X
cp $U/$ST $S/.$ST.tmp && chmod 755 $S/.$ST.tmp && mv $S/.$ST.tmp $S/$ST
md5sum $S/$ST $X/* | tee $X/MD5_install.txt
date > $R9/gpk1_coll2/STOP
LC_ALL=C ls $S | grep -v '\.done$' | tail -5
