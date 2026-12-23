#!/bin/bash
# install the gpk1 bridge stage 98y4b_gpk1bridge_9b (new files only, temp name + mv, CR refused), then end the filler.
# gpk1_bcode/: run_gpk1b_orch.sh, render_gpk1.py, bridge_gen.py, bridge_select.py, textmet.py, MD5SUMS; then
# stages/98y4b_gpk1bridge_9b.sh; then gpk1_coll/STOP (98y4a ends cleanly and the chain's next scan starts 98y4b).
# usage: install_gpk1b.sh UPLOAD_DIR (holding the stage files and, in code/, the python files)
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; S=$W/dopt_sft/stages; X=$R9/gpk1_bcode; U=$1
ST=98y4b_gpk1bridge_9b.sh
FILES="render_gpk1.py bridge_gen.py bridge_select.py textmet.py"
[ ! -e $X ] || { echo "$X exists" >&2; exit 3; }
[ ! -e $S/$ST ] || { echo "$S/$ST exists" >&2; exit 3; }
for f in $U/run_gpk1b_orch.sh $U/$ST; do grep -lI $'\r' $f && { echo "CR in $f" >&2; exit 4; }; bash -n $f; done
for f in $FILES; do grep -lI $'\r' $U/code/$f && { echo "CR in $f" >&2; exit 4; }; done
mkdir -p $X.tmp
cp $U/run_gpk1b_orch.sh $X.tmp/
for f in $FILES; do cp $U/code/$f $X.tmp/; done
( cd $X.tmp && md5sum run_gpk1b_orch.sh $FILES > MD5SUMS )
mv $X.tmp $X
cp $U/$ST $S/.$ST.tmp && chmod 755 $S/.$ST.tmp && mv $S/.$ST.tmp $S/$ST
md5sum $S/$ST $X/MD5SUMS | tee $X/MD5_install.txt
date > $R9/gpk1_coll/STOP
LC_ALL=C ls $S | sed -n '/98y3/,$p'
