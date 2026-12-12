#!/bin/bash
# Install of lab27 round 3 remaining-units stage (coordinator 12-12 11:37). Run on the Orchard login node from the staging
# dir /project/community/wxu2/lab27_r3b_20261212. New files only, each by temp name + mv (the temp names do not end in .sh,
# so the chain never lists a half-written stage): the HOME/cache dir is seeded first, then lab27/lab27_chain_r3b.sh and
# lab27/MD5SUMS_r3b, the stage file last. Nothing existing is rewritten.
set -euo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; D=$W/dopt_sft; H=$(cd "$(dirname "$0")" && pwd)
for f in lab27_chain_r3b.sh 75_lab27r3b_9b.sh; do sed -i 's/\r$//' $H/$f; bash -n $H/$f; done
(cd $H && md5sum -c --quiet MD5SUMS) || { echo "ABORT: staging md5 mismatch"; exit 2; }
for t in $L/lab27_chain_r3b.sh $L/MD5SUMS_r3b $D/stages/75_lab27r3b_9b.sh; do
  [ -e $t ] && { echo "ABORT: $t exists"; exit 3; }
done
CH=$W/cache/home_r3b
if [ ! -e $CH/.seeded ]; then
  mkdir -p $CH/.cache $CH/.nv $CH/.config
  cp -r --preserve=timestamps $HOME/.triton $CH/; cp -r --preserve=timestamps $HOME/.nv/ComputeCache $CH/.nv/; cp -r --preserve=timestamps $HOME/.cache/flashinfer $CH/.cache/
  touch $CH/.seeded; echo "seeded $CH ($(du -sh $CH | cut -f1))"
fi
cp $H/lab27_chain_r3b.sh $L/lab27_chain_r3b.sh.new_20261212; chmod 755 $L/lab27_chain_r3b.sh.new_20261212
mv $L/lab27_chain_r3b.sh.new_20261212 $L/lab27_chain_r3b.sh
(cd $L && md5sum lab27_chain_r3b.sh > MD5SUMS_r3b.new_20261212 && mv MD5SUMS_r3b.new_20261212 MD5SUMS_r3b && md5sum -c MD5SUMS_r3b)
cp $H/75_lab27r3b_9b.sh $D/stages/75_lab27r3b_9b.sh.new_20261212; chmod 755 $D/stages/75_lab27r3b_9b.sh.new_20261212
mv $D/stages/75_lab27r3b_9b.sh.new_20261212 $D/stages/75_lab27r3b_9b.sh
echo "installed $D/stages/75_lab27r3b_9b.sh ($(md5sum < $D/stages/75_lab27r3b_9b.sh | cut -c1-12)) at $(date '+%F %T')"
