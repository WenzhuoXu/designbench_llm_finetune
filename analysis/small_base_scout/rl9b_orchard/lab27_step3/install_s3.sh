#!/bin/bash
# lab27 step 3 install (coordinator order 12-12 midday): behind the running stage 74, in the chain's sorted order,
#   75_lab27r3b_9b.sh       round-3 collection follow-up (loop while units remain, rc 4 without progress, never rc 0 with
#                           units left; HOME and caches under /project/community/wxu2/cache/home_r3b) - the file built and
#                           withdrawn at 11:46, unchanged (md5 e37bbecf)
#   76_lab27s3_train_9b.sh  step-3 rows + training (lab27/step3/lab27s3_train.sh)
#   77_evallab27s3_9b.sh    held-out T4 at seeds 0/1/2 + the three-seed paired table (lab27/step3/eval_lab27s3.sh, tables_s3.sh)
# Each stage file is written under a temp name without .sh (the chain lists only *.sh) and renamed; 75 first, so the chain
# never reaches 76 before 75 exists. Nothing the running stage 74 or the chain reads is touched.
set -euo pipefail
W=/project/community/wxu2; D=$W/dopt_sft/stages; L=$W/dopt_b1_9b/lab27; S3=$L/step3
(cd $L && md5sum -c --quiet MD5SUMS_r3b)
(cd $L/step2 && md5sum -c --quiet MD5SUMS_s2)
(cd $S3 && md5sum -c --quiet MD5SUMS_s3)
for s in 75_lab27r3b_9b 76_lab27s3_train_9b 77_evallab27s3_9b; do
  [ ! -e $D/$s.sh ] && [ ! -e $D/$s.done ] && [ ! -e $D/$s.failed ] || { echo "$D/$s.* exists"; exit 3; }
done
W75=$D/75_lab27r3b_9b.sh.withdrawn_20261212
[ "$(md5sum < $W75 | cut -c1-8)" = e37bbecf ] || { echo "75 file md5 changed"; exit 2; }
mv $W75 $D/75_lab27r3b_9b.sh
for s in 76_lab27s3_train_9b 77_evallab27s3_9b; do
  cp $S3/$s.sh $D/.$s.tmp && chmod 755 $D/.$s.tmp && mv $D/.$s.tmp $D/$s.sh
done
md5sum $D/75_lab27r3b_9b.sh $D/76_lab27s3_train_9b.sh $D/77_evallab27s3_9b.sh
echo "installed $(date '+%F %T')"
