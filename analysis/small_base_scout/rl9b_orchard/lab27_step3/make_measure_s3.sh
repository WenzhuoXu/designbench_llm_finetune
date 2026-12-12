#!/bin/bash
# lab27 step 3 (make_measure_s2.sh with s2 -> s3): measure_orch_lab27s3.sh = rl9beval_orch/code/measure_orch_cap4v.sh (the harness and settings of cs3's
# three-seed numbers: harness 55159df = drc/repo_meas, format v2, B 40, think 8,000 force-closed, answer cap 1,024, k_recent 3,
# max-model-len 131072, student sampler T 1.0 / top-p .95 / top-k 20 / presence 1.5) with the arm renamed (method
# lab27s3_qwen35_9b, actor and checkpoint strings) and N/M taken from the caller. Families come from FAMS (the caller passes
# "T4"). Writes the copy, its md5 and the diff beside it; the original is only read.
set -euo pipefail
S3=/project/community/wxu2/dopt_b1_9b/lab27/step3; SRC=/project/community/wxu2/dopt_b1_9b/rl9beval_orch/code/measure_orch_cap4v.sh
O=$S3/measure_orch_lab27s3.sh
sed -e '1a # lab27 step 3 (12-12): measure_orch_cap4v.sh with the arm renamed to lab27s3_qwen35_9b (make_measure_s3.sh); FAMS from the caller.' \
    -e 's/N=\${N:?N (cap4v checkpoint step) unset}; M=\${M:-\$E\/meas_rl9b_cap\$N}/N=${N:-s3}; M=${M:?M (output dir) unset}/' \
    -e 's/b1cap4v_qwen35_9b_g\$N/lab27s3_qwen35_9b/g' \
    -e 's#^arm_actor() .*#arm_actor() { echo "Qwen/Qwen3.5-9B@c2022362+lab27s3-adapter@$ASHA(merged on base; start cs3 run3-adapter@072eadbc1d5d)"; }#' \
    -e 's#^arm_ckpt() .*#arm_ckpt() { echo "lab27 step 3 adapter (lab27/step3/work/run/final; LoRA r/alpha $RANK, merged bf16 on base Qwen3.5-9B; $MERGED)"; }#' \
    -e 's/9B B1 RL (cap4v step \$N) measurement/lab27 step 3 measurement/' \
    -e 's/="9B B1 RL cap4v (step \$N)"/="lab27 step 3 (screened 27B rows, rounds 1-3)"/' \
    $SRC > $O.tmp
diff $SRC $O.tmp > $S3/measure_orch_lab27s3.diff || true
mv $O.tmp $O
md5sum < $O | cut -d' ' -f1 > $O.md5
echo "lines still naming cap4v outside comments:"; grep -n 'cap4v' $O | grep -v '^[0-9]*:#' || echo "(none)"
echo "diff lines: $(grep -c '^[<>]' $S3/measure_orch_lab27s3.diff)"
