#!/bin/bash
# lab27 round 4: lab27_chain_r4.sh = lab27_chain_r3b.sh (round 3's second collection stage, md5 in MD5SUMS_r3b) with the
# round-4 inputs only: run4, the round-4 states and pool, tag r4chain, input check MD5SUMS_r4c, the 9B role served from
# the node-local merge of the step-3 adapter (r4_merge.sh, run first) with its actor and checkpoint strings. The role keeps
# the name "cs3" (units <sid>__cs3_<j>, the format lab27_score.py and build_rows_s2.py read); it is the step-3 model here.
set -euo pipefail
L=/project/community/wxu2/dopt_b1_9b/lab27; SRC=$L/lab27_chain_r3b.sh; O=$L/lab27_chain_r4.sh
(cd $L && md5sum -c --quiet MD5SUMS_r3b) || { echo "ABORT: MD5SUMS_r3b"; exit 2; }
H1='# lab27 ROUND 4 (coordinator 12-12 19:0x): lab27_chain_r3b.sh with the round-4 inputs (make_chain_r4.sh): run4, states_lab27_r4.jsonl (the step-3 model'"'"'s seed-1/2 T4 train episodes, lab27_draw_r4.py, 370 states), pool r4work/pool, tag r4chain, MD5SUMS_r4c; the 9B role ("cs3" units) is the step-3 model (lab27/step3/work/run/final sha1 3e5fd10398f7) merged into node-local /tmp/lab27r4_merged_lab27s3 by r4/r4_merge.sh before any server starts. The comments below read run4, the round-4 states and the step-3 model for run3, states_lab27_r3 and cs3.'
sed -e "1a $H1" \
    -e 's#^OUT=\$L/run3$#OUT=$L/run4#' \
    -e 's#^POOL=\$R9/pool_r3h_9b$#POOL=$L/r4work/pool#' \
    -e 's#^STATES=\$L/states_lab27_r3.jsonl$#STATES=$L/states_lab27_r4.jsonl#' \
    -e 's#^M9=\$R9/merged_run3$#M9=/tmp/lab27r4_merged_lab27s3#' \
    -e 's#^TAG=r3bchain\${SLURM_JOB_ID:-\$\$}$#TAG=r4chain${SLURM_JOB_ID:-$$}#' \
    -e 's#^(cd \$L \&\& md5sum -c --quiet MD5SUMS_r3) >> \$L/logs/inputs_\$TAG.log 2>\&1 \\$#(cd $L \&\& md5sum -c --quiet MD5SUMS_r4c) >> $L/logs/inputs_$TAG.log 2>\&1 \\#' \
    -e 's#^  || { log "ABORT: \$L/MD5SUMS_r3 check failed"; exit 2; }$#  || { log "ABORT: $L/MD5SUMS_r4c check failed"; exit 2; }\nMERGED=$M9 MERGE_LOGD=$L/logs bash $L/r4/r4_merge.sh >> $L/logs/merge_$TAG.log 2>\&1 \\\n  || { log "ABORT: r4/r4_merge.sh failed ($(tail -1 $L/logs/merge_$TAG.log))"; exit 2; }\nlog "$(tail -1 $L/logs/merge_$TAG.log)"#' \
    -e 's#model=\$M9; conc=50; actor="Qwen/Qwen3.5-9B@c2022362+run3@072eadbc1d5d(merged)"#model=$M9; conc=50; actor="Qwen/Qwen3.5-9B@c2022362+lab27s3@3e5fd10398f7(merged)"#' \
    -e 's#ckpt="\$M9 (merge of adapters/run3/final sha1 072eadbc1d5d)"; extra=""#ckpt="$M9 (merge of lab27/step3/work/run/final sha1 3e5fd10398f7, lab27 step 3)"; extra=""#' \
    $SRC > $O.tmp
bash -n $O.tmp
diff $SRC $O.tmp > $L/r4/lab27_chain_r4.diff || true
n=$(grep -c '^[<>]' $L/r4/lab27_chain_r4.diff)
cat $L/r4/lab27_chain_r4.diff
[ "$n" -eq 22 ] || { echo "ABORT: $n diff lines, 22 expected"; rm -f $O.tmp; exit 3; }
grep -q 'merged_run3\|072eadbc\|pool_r3h\|states_lab27_r3\|/run3' $O.tmp && grep -n 'merged_run3\|072eadbc\|pool_r3h\|states_lab27_r3\|/run3' $O.tmp | grep -v '^[0-9]*:#' && { echo "ABORT: round-3 path left outside comments"; exit 3; }
chmod +x $O.tmp && mv $O.tmp $O
echo "lab27_chain_r4.sh md5 $(md5sum < $O | cut -c1-8)"
