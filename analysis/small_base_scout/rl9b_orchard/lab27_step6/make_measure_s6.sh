#!/bin/bash
# lab27 step 6: measure_orch_lab27s6.sh = step 5's measure_orch_lab27s5.sh (cs3's sampler and settings; table step off;
# problem files from PF_<family>) with the arm renamed (method lab27s6_qwen35_9b, actor, checkpoint and label strings, N
# default s6), the harness lab27/t1c/harness_t1c (55159df + T1pub) and the T1pub solver stack (DOPT_AGFEAS = lab27/t1c/stack/
# agfeas, node-local AGF_TMP, one thread per ngspice deck: lab27_chain_t1c.sh's settings). Writes the copy, its md5 and the
# diff beside it; the original is only read.
set -euo pipefail
S6=/project/community/wxu2/dopt_b1_9b/lab27/step6; SRC=/project/community/wxu2/dopt_b1_9b/lab27/step5/measure_orch_lab27s5.sh
O=$S6/measure_orch_lab27s6.sh
sed -e '3a # lab27 step 6 (12-13): measure_orch_lab27s5.sh with the arm renamed to lab27s6_qwen35_9b, the harness lab27/t1c/harness_t1c and the T1pub solver stack (make_measure_s6.sh); held-out PF_T1pub from the caller.' \
    -e '/^#/!s/lab27s5/lab27s6/g' \
    -e '/^#/!s#lab27 step 5 adapter (lab27/step5/work/run/final#lab27 step 6 adapter (lab27/step6/work/run/final#' \
    -e '/^#/!s/lab27 step 5 measurement/lab27 step 6 measurement/' \
    -e '/^#/!s/="lab27 step 5 (A + B + C rows)"/="lab27 step 6 (step-5 rows + T1pub rows)"/' \
    -e 's/N=\${N:-s5}; M=/N=${N:-s6}; M=/' \
    -e 's#^H=/project/community/wxu2/dopt_b1_9b/lab27/r5/harness_r5 #H=/project/community/wxu2/dopt_b1_9b/lab27/t1c/harness_t1c #' \
    -e '/^export DOPT_CODE=\$H; source \$SOLV\/env.sh; source \$SOLV\/env_pinned.sh; export DOPT_CODE=\$H PYTHONPATH=\$H$/a export DOPT_AGFEAS=/project/community/wxu2/dopt_b1_9b/lab27/t1c/stack/agfeas AGF_TMP=$TMPDIR/agf OMP_NUM_THREADS=1; mkdir -p $AGF_TMP   # T1pub solver stack' \
    $SRC > $O.tmp
diff $SRC $O.tmp > $S6/measure_orch_lab27s6.diff || true
n=$(grep -c '^>' $S6/measure_orch_lab27s6.diff)
cut -c1-200 $S6/measure_orch_lab27s6.diff
[ "$n" -eq 10 ] || { echo "ABORT: $n changed lines, 10 expected"; rm -f $O.tmp; exit 3; }
grep -n 'lab27s5\|step5\|harness_r5' $O.tmp | grep -v '^[0-9]*:#' && { echo "ABORT: step-5 names left outside comments"; rm -f $O.tmp; exit 3; }
bash -n $O.tmp
mv $O.tmp $O
md5sum < $O | cut -d' ' -f1 > $O.md5
echo "measure_orch_lab27s6.sh md5 $(cut -c1-8 $O.md5)"
