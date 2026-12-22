#!/bin/bash
# install_s4b.sh UPDIR: installs stage 98v4b_cbd1data (amendment 10, Gate 4 repair) after stage 98v4. New files only:
# cbd1_s4b (code, run body, MD5 files) and stages/98v4b_cbd1data.sh. Nothing stage 98v4 reads is touched.
set -euo pipefail
U=$(realpath $1)
W=/project/community/wxu2; R9=$W/dopt_b1_9b; S=$W/dopt_sft/stages; XB=$R9/cbd1_s4b
f() { local x; x=$(find $U -type f -path "*/$1" | head -1); [ -n "$x" ] || { echo "missing $1" >&2; exit 2; }; echo $x; }
put() { cp "$1" "$2.tmp.$$" && mv "$2.tmp.$$" "$2"; }
[ ! -e $XB ] && [ ! -e $S/98v4b_cbd1data.sh ] || { echo "already installed" >&2; exit 3; }
if grep -rlI $'\r' $U >/dev/null; then echo "CR in $U" >&2; exit 4; fi
mkdir -p $XB.tmp/code
for x in cbd_gen.py cbd_common.py cbd_plan.py; do put $(f cbd1_prep/s4b/$x) $XB.tmp/code/$x; done
put $(f cbd1_prep/run_98v4b_cbd1data.sh) $XB.tmp/run_98v4b_cbd1data.sh
( cd $XB.tmp/code && md5sum cbd_gen.py cbd_common.py cbd_plan.py > MD5SUMS_s4b ) && \
  ( cd $XB.tmp && md5sum run_98v4b_cbd1data.sh code/cbd_gen.py code/cbd_common.py code/cbd_plan.py code/MD5SUMS_s4b > MD5_stage.txt )
mv $XB.tmp $XB
put $(f cbd1_prep/stage_98v4b_cbd1data.sh) $S/98v4b_cbd1data.sh
md5sum $S/98v4b_cbd1data.sh $XB/MD5_stage.txt | tee -a $R9/cbd1_build/MD5_install_cbd1.txt
ls $S | sed -n '/98v/,$p'
