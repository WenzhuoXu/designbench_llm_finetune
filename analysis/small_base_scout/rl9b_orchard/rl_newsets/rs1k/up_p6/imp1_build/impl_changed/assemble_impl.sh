#!/bin/bash
# imp1: impl_imp1 = a copy of impl_rs1k with the changed files of impl_up laid over it; MD5SUMS rewritten; installed by
# temp name + mv. impl_rs1k is only read.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; U=$R9/imp1_prep/impl_up; T=$R9/impl_imp1.up; D=$R9/impl_imp1
[ ! -e $D ] || { echo "ABORT: $D exists"; exit 1; }
(cd $R9/impl_rs1k && md5sum -c --quiet MD5SUMS)
! grep -rlq $'\r' $U || { echo "ABORT: CR in $U"; exit 1; }
rm -rf $T; cp -a $R9/impl_rs1k $T
find $T -name __pycache__ -prune -exec rm -rf {} +
for f in configs/b1_9b.yaml configs/s_table_imp1.json dopt_rl/adv.py dopt_rl/agent_loop.py dopt_rl/harness_worker.py dopt_rl/lsearch.py \
         dopt_rl/pool.py dopt_rl/reward.py dopt_rl/trainer.py scripts/make_pool_rs1.py; do cp $U/$f $T/$f; done
(cd $T && find . -type f ! -name MD5SUMS | LC_ALL=C sort | xargs md5sum > MD5SUMS && md5sum -c --quiet MD5SUMS)
(cd $R9 && diff -ru impl_rs1k $T > $R9/imp1_prep/impl_imp1_vs_rs1k.diff.tmp || true)
mv $R9/imp1_prep/impl_imp1_vs_rs1k.diff.tmp $R9/imp1_prep/impl_imp1_vs_rs1k.final.diff
mv $T $D
echo "impl_imp1 installed: $(wc -l < $D/MD5SUMS) files; MD5SUMS $(md5sum < $D/MD5SUMS | cut -c1-32)"
diff -rq $R9/impl_rs1k $D | grep -v MD5SUMS || true
