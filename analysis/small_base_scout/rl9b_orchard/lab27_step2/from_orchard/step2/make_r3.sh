#!/bin/bash
# lab27 round 3 fallback (coordinator 12-11 23:10, item 3): files made from round 2's by sed (round-2 files only read).
#   lab27/lab27_chain_r3.sh  = lab27_chain_r2.sh with run3, states_lab27_r3.jsonl, tag r3chain, log tag [lab27r3 chain, MD5SUMS_r3
#   lab27/MD5SUMS_r3         = lab27_collect.py, lab27_draw_r2.py, states_lab27_r3.jsonl, lab27_chain_r3.sh
#   step2/74_lab27r3_9b.sh   = dopt_sft/stages/71_lab27r2_9b.sh with run2 -> run3, lab27_chain_r2 -> lab27_chain_r3, 71 -> 74
# Orchard only (no drc side, no sync); run3 has no ORDER_REVERSE (front to back).
set -euo pipefail
L=/project/community/wxu2/dopt_b1_9b/lab27; S2=$L/step2; D=/project/community/wxu2/dopt_sft
[ -e $L/lab27_chain_r3.sh ] && { echo "lab27_chain_r3.sh exists; not rewritten"; exit 1; }
sed -e '1a # lab27 ROUND 3 (fallback, coordinator 12-11 23:10 item 3): lab27_chain_r2.sh with run3, states_lab27_r3.jsonl (lab27_draw_r2.py, disjoint from rounds 1-2), tag r3chain, MD5SUMS_r3. Orchard only (no drc, no sync); order front to back. The round-2 comments below read run3 for run2.' \
    -e 's#^OUT=\$L/run2$#OUT=$L/run3#' \
    -e 's#^STATES=\$L/states_lab27_r2.jsonl#STATES=$L/states_lab27_r3.jsonl#' \
    -e 's#^TAG=r2chain#TAG=r3chain#' \
    -e 's#\[lab27r2 chain#[lab27r3 chain#' \
    -e 's#MD5SUMS_r2#MD5SUMS_r3#g' \
    $L/lab27_chain_r2.sh > $L/.lab27_chain_r3.sh.tmp
mv $L/.lab27_chain_r3.sh.tmp $L/lab27_chain_r3.sh
diff $L/lab27_chain_r2.sh $L/lab27_chain_r3.sh > $S2/lab27_chain_r3.diff || true
sed -e '1a # lab27 ROUND 3 (fallback, coordinator 12-11 23:10 item 3): 71_lab27r2_9b.sh with run2 -> run3, lab27_chain_r2.sh -> lab27_chain_r3.sh, 71 -> 74. Stop without loss: touch lab27/run3/STOP (the stage exits 0 and the chain moves on).' \
    -e 's#run2#run3#g' -e 's#lab27_chain_r2#lab27_chain_r3#g' -e 's#71_lab27r2#74_lab27r3#g' \
    $D/stages/71_lab27r2_9b.sh > $S2/74_lab27r3_9b.sh
diff $D/stages/71_lab27r2_9b.sh $S2/74_lab27r3_9b.sh > $S2/74_lab27r3_9b.diff || true
mkdir -p $L/run3
(cd $L && md5sum lab27_collect.py lab27_draw_r2.py states_lab27_r3.jsonl lab27_chain_r3.sh > MD5SUMS_r3 && md5sum -c --quiet MD5SUMS_r3)
bash -n $L/lab27_chain_r3.sh && bash -n $S2/74_lab27r3_9b.sh
cat $L/MD5SUMS_r3; md5sum $S2/74_lab27r3_9b.sh
echo "chain diff:"; cat $S2/lab27_chain_r3.diff | cut -c1-200
echo "stage diff:"; cat $S2/74_lab27r3_9b.diff | cut -c1-200
