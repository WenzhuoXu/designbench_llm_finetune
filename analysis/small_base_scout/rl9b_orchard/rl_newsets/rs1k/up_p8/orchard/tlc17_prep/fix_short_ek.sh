#!/bin/bash
# fix_short_ek.sh (12-27, after fix_ep_ek.sh): a8's `missing` also carries the count of every set the readouts did not read (tables/SHORT.txt)
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; HERE=$(cd $(dirname $0) && pwd); cd $R9/tlc17b_ek
[ ! -e $R9/tlc17b_eval ] || { echo "the measurement has started"; exit 1; }
md5sum -c --quiet MD5_stage.txt
for f in readouts_tlc17b.sh a8_tlc17b.py; do cp $HERE/tlc17b_ek/$f .n.$f; ! grep -q $'\r' .n.$f; chmod +x .n.$f; done
bash -n .n.readouts_tlc17b.sh
for f in readouts_tlc17b.sh a8_tlc17b.py; do mv .n.$f $f; done
md5sum $(ls | grep -v -e MD5_stage -e T1PUB_SEEDS) > .s.tmp; mv .s.tmp MD5_stage.txt; md5sum -c --quiet MD5_stage.txt && echo ok
cat MD5_stage.txt; echo "T1PUB_SEEDS installed $(cat T1PUB_SEEDS), prep $(cat $HERE/tlc17b_ek/T1PUB_SEEDS)"
for f in *; do case $f in MD5_stage.txt|measure_*) ;; *) cmp $f $HERE/tlc17b_ek/$f;; esac; done; ls -A | grep '^\.' || true
