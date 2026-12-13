#!/bin/bash
# lab27 round 4: measure_orch_lab27r4gen.sh = step 3's measure_orch_lab27s3.sh (arm lab27s3_qwen35_9b, harness repo_meas,
# cs3's sampler) with two changes: the comment line below, and the per-phase table step off (the episodes are on train
# problems; no table is made from them). The problem file comes from PF_T4 (pf() reads it). The original is only read.
set -euo pipefail
R4=/project/community/wxu2/dopt_b1_9b/lab27/r4; SRC=/project/community/wxu2/dopt_b1_9b/lab27/step3/measure_orch_lab27s3.sh
O=$R4/measure_orch_lab27r4gen.sh
sed -e '1a # lab27 round 4 (12-12): measure_orch_lab27s3.sh with the table step off (make_gen_r4.sh); the problem file from PF_T4 (v4 T4 train).' \
    -e 's/^  tables s\$NS$/  : # table step off (round-4 episodes on train problems)/' \
    $SRC > $O.tmp
diff $SRC $O.tmp > $R4/measure_orch_lab27r4gen.diff || true
mv $O.tmp $O
md5sum < $O | cut -d' ' -f1 > $O.md5
echo "diff lines: $(grep -c '^[<>]' $R4/measure_orch_lab27r4gen.diff)"; cat $R4/measure_orch_lab27r4gen.diff
