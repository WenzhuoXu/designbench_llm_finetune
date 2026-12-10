#!/bin/bash
# cap4v held-out (stage 65; coordinator 12-09 build order edit 5: "held-out stage 65 (three seeds, as 63) follows"): cap3's
# measurement files with the stage name and the previous stage changed; written as NEW files beside cap3's (nothing of cap3's
# is touched). Outputs in this directory first; install copies them into rl9beval_orch / rl9beval_orch/code.
set -euo pipefail
E=/project/community/wxu2/dopt_b1_9b/rl9beval_orch; O=$(dirname $0)
sed -e 's#dopt_b1_9b/cap3 global_step#dopt_b1_9b/cap4v global_step#' -e 's#N (cap3 checkpoint step)#N (cap4v checkpoint step)#' \
    -e 's#(cap3 step \$N)#(cap4v step $N)#' -e 's#b1cap3_qwen35_9b_g#b1cap4v_qwen35_9b_g#g' -e 's#9B B1 RL cap3 (step#9B B1 RL cap4v (step#g' -e 's#b1_9b_cap3_gpg_step#b1_9b_cap4v_gpg_step#' \
    -e 's#dopt_b1_9b/cap3/ckpt_gpg#dopt_b1_9b/cap4v/ckpt_gpg#' \
    -e '1a # cap4v (stage 65, 12-09): measure_orch_cap3.sh with the stage name cap3 -> cap4v (arm name, checkpoint path, log line).' \
    $E/code/measure_orch_cap3.sh > $O/measure_orch_cap4v.sh
md5sum < $O/measure_orch_cap4v.sh | cut -d' ' -f1 > $O/measure_orch_cap4v.sh.md5
diff $E/code/measure_orch_cap3.sh $O/measure_orch_cap4v.sh > $O/measure_orch_cap4v.diff || true
sed -e "s#^STAGE=\$STAGE N3=\$N bash \$E/code/run_seed3_orch_cap3.sh#STAGE=\$STAGE N4=\$N N3C=\$(tr -dc 0-9 < \$R9/cap3/ckpt_gpg/latest_checkpointed_iteration.txt) bash \$E/code/run_seed3_orch_cap4v.sh#" \
    -e '1a # cap4v (stage 65, 12-09): eval_orch_cap3.sh with the three-seed tables of code/run_seed3_orch_cap4v.sh (cap4v vs cs3 and vs cap3).' \
    $E/eval_orch_cap3.sh > $O/eval_orch_cap4v.sh
diff $E/eval_orch_cap3.sh $O/eval_orch_cap4v.sh > $O/eval_orch_cap4v.diff || true
sed -e 's#^STAGE=\${STAGE:?STAGE (cap2 | cap3) unset}#STAGE=${STAGE:?STAGE (cap2 | cap3 | cap4v) unset}#' \
    -e 's#^MD\[cap3\]=\$E/meas_rl9b_cap\${N3:-68};    METH\[cap3\]=b1cap3_qwen35_9b_g\${N3:-68}#N3=${N3C:-${N3:-68}}; MD[cap3]=$E/meas_rl9b_cap$N3;    METH[cap3]=b1cap3_qwen35_9b_g$N3\nMD[cap4v]=$E/meas_rl9b_cap${N4:-0};    METH[cap4v]=b1cap4v_qwen35_9b_g${N4:-0}#' \
    -e 's#cap3) PREV=cap2; UPTO="cap1 cap2 cap3" ;;#cap3) PREV=cap2; UPTO="cap1 cap2 cap3" ;; cap4v) PREV=cap3; UPTO="cap1 cap2 cap3 cap4v" ;;#' \
    -e '1a # cap4v (stage 65, 12-09): run_seed3_orch_cap3.sh plus STAGE cap4v (N4 = cap4v step, N3C = cap3 final step; ref cs3 over\n# cap1, cap2, cap3, cap4v; paired cap4v vs cap3).' \
    $E/code/run_seed3_orch_cap3.sh > $O/run_seed3_orch_cap4v.sh
diff $E/code/run_seed3_orch_cap3.sh $O/run_seed3_orch_cap4v.sh > $O/run_seed3_orch_cap4v.diff || true
ls -la $O; cat $O/*.diff
