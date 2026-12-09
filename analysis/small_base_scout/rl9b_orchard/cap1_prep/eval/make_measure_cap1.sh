#!/bin/bash
# code/measure_rl9b_cap.sh = code/measure_rl9b.sh (make_measure_rl9b.py's output, md5 1cf7984a) with cap1 labels only.
# Writes the diff to logs/MEASURE_CAP.diff and the md5 that eval_rl9b_cap1.sh checks.
set -euo pipefail
E=/home/wxu/dopt_9b/rl9beval; S=$E/code/measure_rl9b.sh; D=$E/code/measure_rl9b_cap.sh
[ "$(md5sum < $S | cut -d' ' -f1)" = 1cf7984ae7050af0c714cf7b15bed2fa ] || { echo "measure_rl9b.sh changed"; exit 1; }
sed -e 's#meas_rl9b_g\$N#meas_rl9b_cap$N#g' \
    -e 's#b1rl_qwen35_9b_g\$N#b1cap1_qwen35_9b_g$N#g' \
    -e 's#b1_9b_run2_gpg_step\$N#b1_9b_cap1_gpg_step$N#g' \
    -e 's#dopt_b1_9b/run2/ckpt_gpg#dopt_b1_9b/cap1/ckpt_gpg#g' \
    -e 's#dopt_b1_9b/run2 global_step#dopt_b1_9b/cap1 global_step#g' \
    -e 's#9B B1 RL run2 (step \$N)#9B B1 RL cap1 (step $N)#g' \
    -e 's#9B B1 RL (run2 step \$N)#9B B1 RL (cap1 step $N)#g' \
    -e 's#(run2 checkpoint step)#(cap1 checkpoint step)#g' $S > $D.tmp
mv $D.tmp $D
diff $S $D > $E/logs/MEASURE_CAP.diff || true
md5sum < $D | cut -d' ' -f1 > $D.md5
echo "measure_rl9b_cap.sh $(cat $D.md5); changed lines: $(grep -c '^>' $E/logs/MEASURE_CAP.diff); remaining run2 mentions:"
grep -n -E 'run2' $D || true
