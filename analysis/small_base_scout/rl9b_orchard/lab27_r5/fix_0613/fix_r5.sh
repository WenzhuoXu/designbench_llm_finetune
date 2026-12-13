#!/bin/bash
# Repair of stage 81 (coordinator 12-13 06:08), run on the Orchard login node while no job reads the r5 scripts.
#  1. phase C (lab27_chain_r5.sh lines 72-74): the per-host solver check ran on the v4 T3/T4 train records, which the
#     rev2 T4 class rejects (no solver revision). It now checks the round-5 problem files, T4 v4.2 and T2pub.
#  2. phase B: r5_states.sh calls lab27_draw_r5.py (T2pub rows kept in the per-round order); the 370-row T4-only states
#     file is moved to r5work so phase B redraws (pool kept: its step is skipped). MD5SUMS_r5 rewritten.
#  Originals are kept as *.orig_0548 in lab27/r5. Exit 0 when every edit is in place.
set -euo pipefail
L=/project/community/wxu2/dopt_b1_9b/lab27; R5=$L/r5; WK=$L/r5work; FX=$HOME/fix_r5_0613
for f in $FX/lab27_draw_r5.py; do sed -i 's/\r$//' $f; done
# 1. phase C
C=$L/lab27_chain_r5.sh
[ "$(sed -n 72p $C)" = 'for F in T3 T4; do' ] || { echo "line 72 differs: $(sed -n 72p $C)"; exit 3; }
[ "$(sed -n 74p $C)" = '    $HPY -m dopt.solver_check $W/dopt/data/families/v4/$F/train.jsonl --per source --n 1 \' ] \
  || { echo "line 74 differs: $(sed -n 74p $C)"; exit 3; }
[ -e $R5/lab27_chain_r5.sh.orig_0548 ] || cp -p $C $R5/lab27_chain_r5.sh.orig_0548
sed -e '72s/.*/for F in T4 T2pub; do   # round 5: the round-5 problem files (the v4 records carry no rev2 revision)/' \
    -e '74s|.*|    PFC=$L/r5/data/T4_v42_train_prelim.jsonl; [ $F = T2pub ] \&\& PFC=$L/r5/data/T2pub_v1_train.jsonl\n    $HPY -m dopt.solver_check $PFC --per source --n 1 \\|' $C > $C.new
diff $C $C.new || true
mv $C.new $C
# 2. phase B
cp $FX/lab27_draw_r5.py $R5/lab27_draw_r5.py
S=$R5/r5_states.sh
[ -e $S.orig_0548 ] || cp -p $S $S.orig_0548
n=$(grep -c '\$DOPT_PY \$R5/lab27_draw_r4.py ' $S); [ "$n" -eq 1 ] || { echo "draw call found $n times"; exit 3; }
sed 's|\$DOPT_PY \$R5/lab27_draw_r4.py |$DOPT_PY $R5/lab27_draw_r5.py |' $S > $S.new
diff $S $S.new || true
mv $S.new $S
[ -e $R5/MD5SUMS_r5.orig_0548 ] || cp -p $R5/MD5SUMS_r5 $R5/MD5SUMS_r5.orig_0548
(cd $R5 && md5sum r5_states.sh r5_pool.py lab27_draw_r5.py r5_merge.sh ../lab27_chain_r5.sh > MD5SUMS_r5.new && mv MD5SUMS_r5.new MD5SUMS_r5 && cat MD5SUMS_r5)
[ -s $L/states_lab27_r5.jsonl ] && mv $L/states_lab27_r5.jsonl $WK/states_lab27_r5.t4only_0548.jsonl
cp -p $WK/states_T4.jsonl $WK/states_T4.0548.jsonl
# the draw as phase B will run it, into the fix dir, to see both families' counts before the stage reruns
for X in "T4 2340" "T2pub 2710"; do
  set -- $X
  python3 $R5/lab27_draw_r5.py $WK/pool none $FX/states_$1.jsonl 8 /dev/null $2 32 $1 370 '__s[12]\.jsonl$' > $FX/draw_summary_$1.json
  echo "$1: $(wc -l < $FX/states_$1.jsonl) states; $(tr -d '\n ' < $FX/draw_summary_$1.json | cut -c1-260)"
done
cmp $FX/states_T4.jsonl $WK/states_T4.0548.jsonl && echo "T4 draw identical to 05:48's"
echo FIX_OK
