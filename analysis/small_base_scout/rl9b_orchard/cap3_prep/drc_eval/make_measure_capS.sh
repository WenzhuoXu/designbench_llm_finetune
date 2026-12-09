#!/bin/bash
# code/measure_rl9b_cap2.sh and code/measure_rl9b_cap3.sh = code/measure_rl9b_cap.sh (cap1's, md5 checked) with the stage
# label only (cap1 -> cap2 / cap3: arm b1capS_qwen35_9b_gN, "9B B1 RL capS (step N)", dopt_b1_9b/capS ckpt path).
# Writes logs/MEASURE_capS.diff and the md5 each eval_rl9b_capS.sh run checks. (coordinator 12-08 21:35 / 12-09 08:20)
set -euo pipefail
E=/home/wxu/dopt_9b/rl9beval; S=$E/code/measure_rl9b_cap.sh
[ "$(md5sum < $S | cut -d' ' -f1)" = "$(cat $S.md5)" ] || { echo "measure_rl9b_cap.sh differs from its md5"; exit 1; }
for ST in cap2 cap3; do
  D=$E/code/measure_rl9b_$ST.sh
  sed -e "s#cap1#$ST#g" $S > $D.tmp
  mv $D.tmp $D
  diff $S $D > $E/logs/MEASURE_$ST.diff || true
  md5sum < $D | cut -d' ' -f1 > $D.md5
  echo "measure_rl9b_$ST.sh $(cat $D.md5); changed lines: $(grep -c '^>' $E/logs/MEASURE_$ST.diff); lines with cap1 left: $(grep -c cap1 $D || true)"
done
