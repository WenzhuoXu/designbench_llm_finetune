#!/bin/bash
# install_s5e.sh UPDIR [XDIR]: builds the 98v5e stage directory in XDIR (default $R9/cbd1_s5e; the walk uses a scratch
# XDIR first) and, for the default only, installs stages 98v5e_cbd1_9b and 98we_evalcbd1_9b (training and eval of cbd1 on
# the 98v4d pairs in cbd1_s5d/data; run dir cbd1e, eval dir cbd1e_eval). New files and directories only; temp name + mv.
set -euo pipefail
U=$(realpath $1)
W=/project/community/wxu2; R9=$W/dopt_b1_9b; S=$W/dopt_sft/stages; B=$R9/cbd1_build
X5=${2:-$R9/cbd1_s5e}; X5O=$R9/cbd1_s5d
f() { local x; x=$(find $U -type f -path "*/$1" | head -1); [ -n "$x" ] || { echo "missing $1" >&2; exit 2; }; echo $x; }
put() { cp "$1" "$2.tmp.$$" && mv "$2.tmp.$$" "$2"; }
[ ! -e $X5 ] || { echo "$X5 exists" >&2; exit 3; }
if [ -z "${2:-}" ]; then
  for d in $R9/cbd1e $R9/cbd1e_eval; do [ ! -e $d ] || { echo "$d exists" >&2; exit 3; }; done
  for s in 98v5e_cbd1_9b.sh 98we_evalcbd1_9b.sh; do [ ! -e $S/$s ] || { echo "$S/$s exists" >&2; exit 3; }; done
fi
if grep -rlI $'\r' $U >/dev/null; then echo "CR in $U" >&2; exit 4; fi
mkdir -p $X5.tmp
put $(f cbd1_prep/run_98v5e_cbd1.sh) $X5.tmp/run_98v5e_cbd1.sh
put $(f cbd1_prep/s5e_eval_cbd1.sh) $X5.tmp/eval_cbd1.sh
put $(f cbd1_prep/s5e_readouts_cbd1.sh) $X5.tmp/readouts_cbd1.sh
put $(f cbd1_prep/s5e/walk_98v5e.sh) $X5.tmp/walk_98v5e.sh
put $(f cbd1_prep/s5e/walk_cbd.py) $X5.tmp/walk_cbd.py
put $X5O/REFS_cbd1.env $X5.tmp/REFS_cbd1.env
put $X5O/SPEC.env $X5.tmp/SPEC.env
grep -v '^START_REASON=' $X5O/START.env > $X5.tmp/START.env
echo 'START_REASON="coordinator 12-22 (SFT_GEMINI.md amendments 4, 11 and 12; 98v5d aborted on its import check: cbd1 on the 98v4d pairs starts from merged_fcr1g17)"' >> $X5.tmp/START.env
( cd $X5.tmp && md5sum run_98v5e_cbd1.sh SPEC.env START.env > MD5_stage.txt && md5sum eval_cbd1.sh readouts_cbd1.sh REFS_cbd1.env > MD5SUMS_evalcbd1 )
mv $X5.tmp $X5
[ -n "${2:-}" ] && { echo "built $X5"; exit 0; }
put $(f cbd1_prep/stage_98v5e_cbd1_9b.sh) $S/98v5e_cbd1_9b.sh
put $(f cbd1_prep/98we_evalcbd1_9b.sh) $S/98we_evalcbd1_9b.sh
md5sum $S/98v5e_cbd1_9b.sh $S/98we_evalcbd1_9b.sh $X5/MD5_stage.txt $X5/MD5SUMS_evalcbd1 | tee -a $B/MD5_install_cbd1.txt
LC_ALL=C.UTF-8 ls $S | sed -n '/98v5/,$p'
