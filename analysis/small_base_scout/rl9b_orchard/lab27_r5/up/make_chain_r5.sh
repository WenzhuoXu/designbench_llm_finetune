#!/bin/bash
# lab27 round 5: lab27_chain_r5.sh = lab27_chain_r4.sh (round 4's collection, md5 in r4/MD5SUMS_r4) with the round-5
# inputs only: run5, the round-5 states (T4 v4.2 + T2pub) and pool, tag r5chain, input check MD5SUMS_r5c, the harness
# lab27/r5/harness_r5 (T4 = ThermalEnvR2 on rev2, T2pub registered; a cp -a of 55159df, so its COMMIT check stands), the
# 9B role served from the node-local merge of the step-4 adapter (r5_merge.sh, run first; its sha1 S4SHA read after the
# merge) with its actor and checkpoint strings. The role keeps the name "cs3" (units <sid>__cs3_<j>, the format
# lab27_score.py and build_rows_s2.py read); it is the step-4 model here.
set -euo pipefail
L=/project/community/wxu2/dopt_b1_9b/lab27; SRC=$L/lab27_chain_r4.sh; O=$L/lab27_chain_r5.sh
(cd $L/r4 && md5sum -c --quiet MD5SUMS_r4) || { echo "ABORT: r4/MD5SUMS_r4"; exit 2; }
H1='# lab27 ROUND 5 (coordinator 12-13 02:0x): lab27_chain_r4.sh with the round-5 inputs (make_chain_r5.sh): run5, states_lab27_r5.jsonl (the step-4 model'"'"'s seed-1/2 episodes on the v4.2 T4 and T2pub train problems, lab27_draw_r4.py per family, 370 + 370 states), pool r5work/pool, tag r5chain, MD5SUMS_r5c, harness lab27/r5/harness_r5 (T4 solved on rev2); the 9B role ("cs3" units) is the step-4 model (lab27/step4/work/run/final, sha1 S4SHA read after the merge) merged into node-local /tmp/lab27r5_merged_lab27s4 by r5/r5_merge.sh before any server starts. The comments below read run5, the round-5 states and the step-4 model for run4, states_lab27_r4 and the step-3 model.'
sed -e "1a $H1" \
    -e 's#^OUT=\$L/run4$#OUT=$L/run5#' \
    -e 's#^H=\$R9/harness$#H=$L/r5/harness_r5#' \
    -e 's#^POOL=\$L/r4work/pool$#POOL=$L/r5work/pool#' \
    -e 's#^STATES=\$L/states_lab27_r4.jsonl$#STATES=$L/states_lab27_r5.jsonl#' \
    -e 's#^M9=/tmp/lab27r4_merged_lab27s3$#M9=/tmp/lab27r5_merged_lab27s4#' \
    -e 's#^TAG=r4chain\${SLURM_JOB_ID:-\$\$}$#TAG=r5chain${SLURM_JOB_ID:-$$}#' \
    -e 's#^(cd \$L \&\& md5sum -c --quiet MD5SUMS_r4c) >> \$L/logs/inputs_\$TAG.log 2>\&1 \\$#(cd $L \&\& md5sum -c --quiet MD5SUMS_r5c) >> $L/logs/inputs_$TAG.log 2>\&1 \\#' \
    -e 's#^  || { log "ABORT: \$L/MD5SUMS_r4c check failed"; exit 2; }$#  || { log "ABORT: $L/MD5SUMS_r5c check failed"; exit 2; }#' \
    -e 's#^MERGED=\$M9 MERGE_LOGD=\$L/logs bash \$L/r4/r4_merge.sh >> \$L/logs/merge_\$TAG.log 2>\&1 \\$#MERGED=$M9 MERGE_LOGD=$L/logs bash $L/r5/r5_merge.sh >> $L/logs/merge_$TAG.log 2>\&1 \\#' \
    -e 's#^  || { log "ABORT: r4/r4_merge.sh failed (\$(tail -1 \$L/logs/merge_\$TAG.log))"; exit 2; }$#  || { log "ABORT: r5/r5_merge.sh failed ($(tail -1 $L/logs/merge_$TAG.log))"; exit 2; }\nS4SHA=$(sha1sum < $L/step4/work/run/final/adapter_model.safetensors | cut -c1-12)#' \
    -e 's#actor="Qwen/Qwen3.5-9B@c2022362+lab27s3@3e5fd10398f7(merged)"#actor="Qwen/Qwen3.5-9B@c2022362+lab27s4@$S4SHA(merged)"#' \
    -e 's#ckpt="\$M9 (merge of lab27/step3/work/run/final sha1 3e5fd10398f7, lab27 step 3)"; extra=""#ckpt="$M9 (merge of lab27/step4/work/run/final sha1 $S4SHA, lab27 step 4)"; extra=""#' \
    $SRC > $O.tmp
bash -n $O.tmp
diff $SRC $O.tmp > $L/r5/lab27_chain_r5.diff || true
n=$(grep -c '^[<>]' $L/r5/lab27_chain_r5.diff)
cat $L/r5/lab27_chain_r5.diff
[ "$n" -eq 26 ] || { echo "ABORT: $n diff lines, 26 expected"; rm -f $O.tmp; exit 3; }
grep -n 'lab27r4_merged\|3e5fd10398f7\|r4work\|states_lab27_r4\|/run4\|r4_merge\|MD5SUMS_r4c\|R9/harness' $O.tmp | grep -v '^[0-9]*:#' && { echo "ABORT: round-4 path left outside comments"; rm -f $O.tmp; exit 3; }
chmod +x $O.tmp && mv $O.tmp $O
echo "lab27_chain_r5.sh md5 $(md5sum < $O | cut -c1-8)"
