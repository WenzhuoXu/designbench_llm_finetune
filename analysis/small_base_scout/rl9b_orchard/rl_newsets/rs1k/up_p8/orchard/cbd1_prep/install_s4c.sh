#!/bin/bash
# install_s4c.sh UPDIR: installs stages 98v4c_cbd1data (amendment 11), 98v5c_cbd1_9b and 98wc_evalcbd1_9b (training and
# eval of cbd1 on 98v4c's pairs; run dir cbd1c, eval dir cbd1c_eval). New files and directories only; temp name + mv.
set -euo pipefail
U=$(realpath $1)
W=/project/community/wxu2; R9=$W/dopt_b1_9b; S=$W/dopt_sft/stages; B=$R9/cbd1_build
XC=$R9/cbd1_s4c; X5=$R9/cbd1_s5c; X5O=$R9/cbd1_s5
f() { local x; x=$(find $U -type f -path "*/$1" | head -1); [ -n "$x" ] || { echo "missing $1" >&2; exit 2; }; echo $x; }
put() { cp "$1" "$2.tmp.$$" && mv "$2.tmp.$$" "$2"; }
for d in $XC $X5 $R9/cbd1c $R9/cbd1c_eval; do [ ! -e $d ] || { echo "$d exists" >&2; exit 3; }; done
for s in 98v4c_cbd1data.sh 98v5c_cbd1_9b.sh 98wc_evalcbd1_9b.sh; do [ ! -e $S/$s ] || { echo "$S/$s exists" >&2; exit 3; }; done
if grep -rlI $'\r' $U >/dev/null; then echo "CR in $U" >&2; exit 4; fi
# data stage
mkdir -p $XC.tmp/code
for x in cbd_cond.py cbd_common.py cbd_plan.py cbd_wq50.py; do put $(f cbd1_prep/s4c/$x) $XC.tmp/code/$x; done
put $(f cbd1_prep/run_98v4c_cbd1data.sh) $XC.tmp/run_98v4c_cbd1data.sh
put $B/lcapw.json $XC.tmp/lcapw.json
( cd $XC.tmp/code && md5sum cbd_cond.py cbd_common.py cbd_plan.py cbd_wq50.py > MD5SUMS_s4c )
( cd $XC.tmp && md5sum run_98v4c_cbd1data.sh lcapw.json code/MD5SUMS_s4c > MD5_stage.txt )
mv $XC.tmp $XC
# training + eval stage files (impl_cbd1 unchanged)
mkdir -p $X5.tmp/data
put $(f cbd1_prep/run_98v5c_cbd1.sh) $X5.tmp/run_98v5c_cbd1.sh
put $(f cbd1_prep/s5c_eval_cbd1.sh) $X5.tmp/eval_cbd1.sh
put $(f cbd1_prep/s5c_readouts_cbd1.sh) $X5.tmp/readouts_cbd1.sh
put $X5O/REFS_cbd1.env $X5.tmp/REFS_cbd1.env
put $X5O/SPEC.env $X5.tmp/SPEC.env
grep -v '^START_REASON=' $X5O/START.env > $X5.tmp/START.env
echo 'START_REASON="coordinator 12-22 (SFT_GEMINI.md amendments 4 and 11: cbd1 on 98v4c pairs starts from merged_fcr1g17)"' >> $X5.tmp/START.env
( cd $X5.tmp && md5sum run_98v5c_cbd1.sh SPEC.env START.env > MD5_stage.txt && md5sum eval_cbd1.sh readouts_cbd1.sh REFS_cbd1.env > MD5SUMS_evalcbd1 )
mv $X5.tmp $X5
# stages last
put $(f cbd1_prep/stage_98v4c_cbd1data.sh) $S/98v4c_cbd1data.sh
put $(f cbd1_prep/stage_98v5c_cbd1_9b.sh) $S/98v5c_cbd1_9b.sh
put $(f cbd1_prep/98wc_evalcbd1_9b.sh) $S/98wc_evalcbd1_9b.sh
md5sum $S/98v4c_cbd1data.sh $S/98v5c_cbd1_9b.sh $S/98wc_evalcbd1_9b.sh $XC/MD5_stage.txt $X5/MD5_stage.txt $X5/MD5SUMS_evalcbd1 | tee -a $B/MD5_install_cbd1.txt
LC_ALL=C.UTF-8 ls $S | sed -n '/98v4/,$p'
