#!/bin/bash
# lab27 round 4, install of phase A and stage 78 (12-12 evening). New files only; 78 by temp name + mv.
set -euo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; R4=$L/r4; U=$L/r4_upload; D=$W/dopt_sft
cd $U && sed -i 's/\r$//' *.sh
mkdir -p $R4 $L/r4work $L/run4
cp r4_gen.sh r4_merge.sh make_gen_r4.sh install_r4a.sh $R4/
bash $R4/make_gen_r4.sh
for f in $R4/r4_gen.sh $R4/r4_merge.sh $R4/measure_orch_lab27r4gen.sh $U/78_lab27r4_9b.sh; do bash -n $f; done
(cd $R4 && md5sum r4_gen.sh r4_merge.sh measure_orch_lab27r4gen.sh make_gen_r4.sh > .MD5SUMS_r4a.new && mv .MD5SUMS_r4a.new MD5SUMS_r4a && md5sum -c --quiet MD5SUMS_r4a && echo r4a_md5ok)
[ -e $D/stages/78_lab27r4_9b.sh ] && { echo "78 already present"; exit 1; }
cp $U/78_lab27r4_9b.sh $D/stages/.78_lab27r4_9b.tmp && chmod +x $D/stages/.78_lab27r4_9b.tmp && mv $D/stages/.78_lab27r4_9b.tmp $D/stages/78_lab27r4_9b.sh
cp $U/78_lab27r4_9b.sh $R4/78_lab27r4_9b.sh.installed
echo "installed $(date '+%F %T') md5 $(md5sum < $D/stages/78_lab27r4_9b.sh | cut -c1-8)"
ls -la $D/stages | tail -4; df -h $L | tail -1
