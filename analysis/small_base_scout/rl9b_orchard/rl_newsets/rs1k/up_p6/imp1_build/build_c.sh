#!/bin/bash
# imp1, drc excluded (coordinator 12-16 09:40): impl_imp1c (= impl_imp1 with the s table from pool2's 18 episodes only),
# imp1c_prep (SPEC.env of pool_imp1c, copies of the start-rule files, MD5SUMS_stage_i5) and the replacement stage file
# imp1c_prep/98h_imp1_9b.sh (the installed 98h with IMPL / POOL / I5 / POOL_DREL pointed at the c files). Places nothing
# in stages/. New files only; impl_imp1, pool_imp1b and imp1_prep are read, never written.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; I=$R9/imp1_prep; C=$R9/imp1c_prep; S=/project/community/wxu2/dopt_sft/stages
[ ! -e $R9/impl_imp1c ] || { echo "ABORT: impl_imp1c exists"; exit 1; }
grep -q '^POOL_SHA1=4a483e4c694824d2d9ebe52fb42f00e7a2eb15a0$' $C/SPEC.env
[ "$(sha1sum < $R9/pool_imp1c/pool.jsonl | cut -c1-40)" = 4a483e4c694824d2d9ebe52fb42f00e7a2eb15a0 ]
rm -rf $R9/impl_imp1c.up; cp -a $R9/impl_imp1 $R9/impl_imp1c.up
find $R9/impl_imp1c.up -name __pycache__ -type d -exec rm -rf {} +
cp $C/s_table.json $R9/impl_imp1c.up/configs/s_table_imp1.json
(cd $R9/impl_imp1c.up && md5sum $(awk '{print $2}' MD5SUMS) > MD5SUMS.new && mv MD5SUMS.new MD5SUMS && md5sum -c --quiet MD5SUMS)
diff -r $R9/impl_imp1 $R9/impl_imp1c.up | grep -v '^diff\|^---\|^[0-9]' | head -40 || true
mv $R9/impl_imp1c.up $R9/impl_imp1c
for f in decide_start_imp1.sh start_rule_imp1.py; do cp $I/$f $C/.$f.new && mv $C/.$f.new $C/$f; cmp $I/$f $C/$f; done
chmod 755 $C/decide_start_imp1.sh
(cd $C && md5sum decide_start_imp1.sh start_rule_imp1.py SPEC.env > .MD5SUMS_stage_i5.new && mv .MD5SUMS_stage_i5.new MD5SUMS_stage_i5 && md5sum -c --quiet MD5SUMS_stage_i5)
python3 - $S/98h_imp1_9b.sh $C/.98h_imp1_9b.sh.new <<'PY'
import sys
s = open(sys.argv[1], encoding="utf-8").read()
for a, b in [("IMPL=$R9/impl_imp1\n", "IMPL=$R9/impl_imp1c\n"), ("POOL=$R9/pool_imp1b\n", "POOL=$R9/pool_imp1c\n"),
             ("I5=$R9/imp1_prep\n", "I5=$R9/imp1c_prep\n"), ("POOL_DREL=orchard/project/dopt_b1_9b/pool_imp1b", "POOL_DREL=orchard/project/dopt_b1_9b/pool_imp1c")]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
lines = s.split("\n")
note = ["# 12-16 (coordinator 09:40): the drc shards are excluded (not samples of the stage's start policy). Trainer",
        "# impl_imp1c = impl_imp1 with configs/s_table_imp1.json from pool2's 18 episodes only (imp1c_prep/s_table.json);",
        "# pool pool_imp1c (pool2 + restorable Flash continuations + pool_rs1 repair; sha1 in imp1c_prep/SPEC.env); start-rule",
        "# files copied unchanged into imp1c_prep (MD5SUMS_stage_i5). The comments below still name the earlier paths."]
lines[1:1] = note
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("\n".join(lines))
PY
bash -n $C/.98h_imp1_9b.sh.new; ! grep -q $'\r' $C/.98h_imp1_9b.sh.new
mv $C/.98h_imp1_9b.sh.new $C/98h_imp1_9b.sh
diff $S/98h_imp1_9b.sh $C/98h_imp1_9b.sh || true
md5sum $R9/impl_imp1c/MD5SUMS $R9/impl_imp1c/configs/s_table_imp1.json $C/* $R9/pool_imp1c/pool.jsonl
