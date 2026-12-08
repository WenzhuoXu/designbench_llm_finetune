#!/bin/bash
# code/measure_rl9b_rk.sh = code/measure_rl9b.sh (make_measure_rl9b.py's output, md5 1cf7984a) with run2k labels only.
# Writes the diff to logs/MEASURE_RK.diff and the md5 that eval_rl9b_run2k.sh checks.
set -euo pipefail
E=/home/wxu/dopt_9b/rl9beval; S=$E/code/measure_rl9b.sh; D=$E/code/measure_rl9b_rk.sh
[ "$(md5sum < $S | cut -d' ' -f1)" = 1cf7984ae7050af0c714cf7b15bed2fa ] || { echo "measure_rl9b.sh changed"; exit 1; }
sed -e 's#meas_rl9b_g\$N#meas_rl9b_rk$N#g' \
    -e 's#b1rl_qwen35_9b_g\$N#b1rl_qwen35_9b_rk$N#g' \
    -e 's#b1_9b_run2_gpg_step\$N#b1_9b_run2k_gpg_step$N#g' \
    -e 's#dopt_b1_9b/run2/ckpt_gpg#dopt_b1_9b/run2k/ckpt_gpg#g' \
    -e 's#dopt_b1_9b/run2 global_step#dopt_b1_9b/run2k global_step#g' \
    -e 's#9B B1 RL run2 (step \$N)#9B B1 RL run2k (step $N)#g' \
    -e 's#9B B1 RL (run2 step \$N)#9B B1 RL (run2k step $N)#g' \
    -e 's#(run2 checkpoint step)#(run2k checkpoint step)#g' $S > $D.tmp
mv $D.tmp $D
diff $S $D > $E/logs/MEASURE_RK.diff || true
md5sum < $D | cut -d' ' -f1 > $D.md5
echo "measure_rl9b_rk.sh $(cat $D.md5); changed lines: $(grep -c '^>' $E/logs/MEASURE_RK.diff); remaining run2 / _g\$N mentions:"
grep -n -E 'run2[^k]|_g\$N' $D || true
