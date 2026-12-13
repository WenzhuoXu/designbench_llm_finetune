#!/bin/bash
# lab27 step 5: measure_orch_lab27s5.sh = round 5's measure_orch_lab27r5gen.sh (harness_r5: rev2 T4 and T2pub; step 4's
# arm with cs3's sampler and settings; table step off; problem files from PF_T4 / PF_T2pub) with the arm renamed (method
# lab27s5_qwen35_9b, actor, checkpoint and label strings, N default s5). Writes the copy, its md5 and the diff beside it;
# the original is only read.
set -euo pipefail
S5=/project/community/wxu2/dopt_b1_9b/lab27/step5; SRC=/project/community/wxu2/dopt_b1_9b/lab27/r5/measure_orch_lab27r5gen.sh
O=$S5/measure_orch_lab27s5.sh
sed -e '2a # lab27 step 5 (12-13): measure_orch_lab27r5gen.sh with the arm renamed to lab27s5_qwen35_9b (make_measure_s5.sh); held-out PF_T4 / PF_T2pub from the caller.' \
    -e '/^#/!s/lab27s4/lab27s5/g' \
    -e '/^#/!s#lab27 step 4 adapter (lab27/step4/work/run/final#lab27 step 5 adapter (lab27/step5/work/run/final#' \
    -e '/^#/!s/lab27 step 4 measurement/lab27 step 5 measurement/' \
    -e '/^#/!s/="lab27 step 4 (screened 27B rows, rounds 1-4)"/="lab27 step 5 (A + B + C rows)"/' \
    -e 's/N=\${N:-s4}; M=/N=${N:-s5}; M=/' \
    $SRC > $O.tmp
diff $SRC $O.tmp > $S5/measure_orch_lab27s5.diff || true
n=$(grep -c '^>' $S5/measure_orch_lab27s5.diff)
cat $S5/measure_orch_lab27s5.diff | cut -c1-200
[ "$n" -eq 8 ] || { echo "ABORT: $n changed lines, 8 expected"; rm -f $O.tmp; exit 3; }
grep -n 'lab27s4\|step4' $O.tmp | grep -v '^[0-9]*:#' && { echo "ABORT: step-4 names left outside comments"; rm -f $O.tmp; exit 3; }
bash -n $O.tmp
mv $O.tmp $O
md5sum < $O | cut -d' ' -f1 > $O.md5
echo "measure_orch_lab27s5.sh md5 $(cut -c1-8 $O.md5)"
