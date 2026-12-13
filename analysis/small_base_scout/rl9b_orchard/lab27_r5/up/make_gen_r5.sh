#!/bin/bash
# lab27 round 5: measure_orch_lab27r5gen.sh = step 4's measure_orch_lab27s4.sh (arm lab27s4_qwen35_9b, cs3's sampler and
# settings; only read) with three changes: a comment line, the harness H = lab27/r5/harness_r5 (T4 -> ThermalEnvR2 rev2,
# T2pub registered, unscored save), and the per-phase table step off (the episodes are on train problems). The problem
# files come from PF_T4 / PF_T2pub (pf() reads them).
set -euo pipefail
L=/project/community/wxu2/dopt_b1_9b/lab27; R5=$L/r5; SRC=$L/step4/measure_orch_lab27s4.sh; O=$R5/measure_orch_lab27r5gen.sh
sed -e '1a # lab27 round 5 (12-13): measure_orch_lab27s4.sh with the harness lab27/r5/harness_r5 (rev2 T4, T2pub) and the table step off (make_gen_r5.sh); problem files from PF_T4 / PF_T2pub.' \
    -e 's#^H=\$W/repo_meas #H=/project/community/wxu2/dopt_b1_9b/lab27/r5/harness_r5 #' \
    -e 's/^  tables s\$NS$/  : # table step off (round-5 episodes on train problems)/' \
    $SRC > $O.tmp
diff $SRC $O.tmp > $R5/measure_orch_lab27r5gen.diff || true
n=$(grep -c '^[<>]' $R5/measure_orch_lab27r5gen.diff)
cat $R5/measure_orch_lab27r5gen.diff
[ "$n" -eq 5 ] || { echo "ABORT: $n diff lines, 5 expected"; rm -f $O.tmp; exit 3; }
grep -n 'repo_meas' $O.tmp | grep -v '^[0-9]*:#' | grep -v '^[0-9]*:H=.*# dopt of branch' && { echo "ABORT: repo_meas used outside comments"; rm -f $O.tmp; exit 3; }
bash -n $O.tmp
mv $O.tmp $O
md5sum < $O | cut -d' ' -f1 > $O.md5
echo "measure_orch_lab27r5gen.sh md5 $(cut -c1-8 $O.md5)"
