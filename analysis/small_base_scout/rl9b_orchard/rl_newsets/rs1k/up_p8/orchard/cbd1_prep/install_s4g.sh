#!/bin/bash
# install_s4g.sh UPDIR: installs stage 98v3g_cbd1gates (parallel Gates 1-3 before stage 98v4). New files only.
set -euo pipefail
U=$(realpath $1)
W=/project/community/wxu2; R9=$W/dopt_b1_9b; S=$W/dopt_sft/stages; XG=$R9/cbd1_s4g
f() { local x; x=$(find $U -type f -path "*/$1" | head -1); [ -n "$x" ] || { echo "missing $1" >&2; exit 2; }; echo $x; }
put() { cp "$1" "$2.tmp.$$" && mv "$2.tmp.$$" "$2"; }
[ ! -e $XG ] && [ ! -e $S/98v3g_cbd1gates.sh ] || { echo "already installed" >&2; exit 3; }
if grep -rlI $'\r' $U >/dev/null; then echo "CR in $U" >&2; exit 4; fi
mkdir -p $XG.tmp/code
put $(f cbd1_prep/cbd_gates_par.py) $XG.tmp/code/cbd_gates_par.py
put $(f cbd1_prep/run_98v3g_cbd1gates.sh) $XG.tmp/run_98v3g_cbd1gates.sh
( cd $XG.tmp/code && md5sum cbd_gates_par.py > MD5SUMS_s4g ) && ( cd $XG.tmp && md5sum run_98v3g_cbd1gates.sh code/cbd_gates_par.py > MD5_stage.txt )
mv $XG.tmp $XG
put $(f cbd1_prep/stage_98v3g_cbd1gates.sh) $S/98v3g_cbd1gates.sh
md5sum $S/98v3g_cbd1gates.sh $XG/MD5_stage.txt | tee -a $R9/cbd1_build/MD5_install_cbd1.txt
ls $S | sed -n '/98v/,$p'
