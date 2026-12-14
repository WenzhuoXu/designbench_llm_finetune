#!/bin/bash
# rs1 held-out measurement: rs1_prep/measure_orch_rs1.sh = lab27 step 6's measure_orch_lab27s6.sh (cs3's sampler and
# settings: format v2, B 40, think force-closed at 8,000, answer cap 1,024, k_recent 3, model-card sampling, solver check,
# verify; table step off; problem files from PF_<family>; T1pub solver stack) with the harness dopt_b1_9b/harness_rs1 (the
# same files as lab27/t1c/harness_t1c, HARNESS_RS1.md5) and the arm's names taken from the caller (ARM_METHOD, ARM_TAG,
# ARM_ON, ARM_CKPT, ARM_LABEL) in place of the step-6 strings, so one copy measures the rs1 model and, where the start
# model has no stored episodes, the start model. Writes the copy, its md5 and the diff beside it; the original is only read.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; P=$R9/rs1_prep; SRC=$R9/lab27/step6/measure_orch_lab27s6.sh
O=$P/measure_orch_rs1.sh
[ "$(md5sum < $SRC | cut -d' ' -f1)" = "$(cat $SRC.md5)" ] || { echo "ABORT: $SRC differs from its md5"; exit 2; }
sed -e '4a # rs1 (12-13): measure_orch_lab27s6.sh with the harness dopt_b1_9b/harness_rs1 and the arm names from the caller (ARM_METHOD, ARM_TAG, ARM_ON, ARM_CKPT, ARM_LABEL; make_measure_rs1.sh).' \
    -e 's#^H=/project/community/wxu2/dopt_b1_9b/lab27/t1c/harness_t1c #H=/project/community/wxu2/dopt_b1_9b/harness_rs1 #' \
    -e 's/N=\${N:-s6}; M=/N=${N:?N unset}; M=/' \
    -e 's/^MERGED=\${MERGED:?MERGED (merged RL dir) unset}$/&\n: "${ARM_METHOD:?ARM_METHOD unset}" "${ARM_TAG:?ARM_TAG unset}" "${ARM_ON:?ARM_ON unset}" "${ARM_CKPT:?ARM_CKPT unset}" "${ARM_LABEL:?ARM_LABEL unset}"/' \
    -e 's/^log "lab27 step 6 measurement: /log "$ARM_LABEL measurement: /' \
    -e 's/^arm_actor() { echo ".*"; }$/arm_actor() { echo "Qwen\/Qwen3.5-9B@c2022362+$ARM_TAG@$ASHA($ARM_ON)"; }/' \
    -e 's/^arm_ckpt() { echo ".*"; }$/arm_ckpt() { echo "$ARM_CKPT (LoRA r\/alpha $RANK, merged bf16; $MERGED)"; }/' \
    -e '/^#/!s/="lab27 step 6 (step-5 rows + T1pub rows)"/="$ARM_LABEL"/' \
    -e '/^#/!s/lab27s6_qwen35_9b/$ARM_METHOD/g' \
    $SRC > $O.tmp
diff $SRC $O.tmp > $P/measure_orch_rs1.diff || true
n=$(grep -c '^>' $P/measure_orch_rs1.diff)
cut -c1-220 $P/measure_orch_rs1.diff
[ "$n" -eq 10 ] || { echo "ABORT: $n changed lines, 10 expected"; rm -f $O.tmp; exit 3; }
grep -n 'lab27s6\|lab27 step 6\|harness_t1c\|step6' $O.tmp | grep -v '^[0-9]*:#' && { echo "ABORT: step-6 names left outside comments"; rm -f $O.tmp; exit 3; }
grep -q '^arm_method() { echo \$ARM_METHOD; }$' $O.tmp && grep -q '^arm_actor() { echo "Qwen/Qwen3.5-9B@c2022362+\$ARM_TAG@\$ASHA(\$ARM_ON)"; }$' $O.tmp \
  && grep -q '^H=/project/community/wxu2/dopt_b1_9b/harness_rs1 ' $O.tmp || { echo "ABORT: an arm line was not rewritten"; rm -f $O.tmp; exit 3; }
bash -n $O.tmp
mv $O.tmp $O
md5sum < $O | cut -d' ' -f1 > $O.md5
echo "measure_orch_rs1.sh md5 $(cut -c1-8 $O.md5)"
