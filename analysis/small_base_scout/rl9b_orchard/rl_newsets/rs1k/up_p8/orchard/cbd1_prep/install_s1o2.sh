#!/bin/bash
# cbd1 Stream 1 Orchard v2 install (new files only, temp name + mv, CR stripped): body run_s1_orch2.sh, code/MD5SUMS_s1o2,
# gate stages/98v2_cbd1s1_27b.sh (98v's gate with B = run_s1_orch2.sh). GO already present: the chain runs it next.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D=$R9/cbd1_s1; U=$D/up; S=$W/dopt_sft/stages
[ ! -e $D/run_s1_orch2.sh ] && [ ! -e $S/98v2_cbd1s1_27b.sh ] || { echo "v2 exists"; exit 2; }
tr -d '\r' < $U/run_s1_orch2.sh > $D/run_s1_orch2.sh.new && chmod 755 $D/run_s1_orch2.sh.new && bash -n $D/run_s1_orch2.sh.new \
  && mv $D/run_s1_orch2.sh.new $D/run_s1_orch2.sh
(cd $D/code && md5sum beam_collect.py ../roots.json ../run_s1_orch2.sh ../roots_orchard.txt ../roots_orch_a.txt \
   ../roots_orch_b.txt > MD5SUMS_s1o2.tmp && mv MD5SUMS_s1o2.tmp MD5SUMS_s1o2 && md5sum -c --quiet MD5SUMS_s1o2) && echo "MD5SUMS_s1o2 ok"
sed -e 's#^B=$X/run_s1_orch.sh$#B=$X/run_s1_orch2.sh#' -e 's#^ME=98v_cbd1s1_27b$#ME=98v2_cbd1s1_27b#' \
    -e '2i # 98v2_cbd1s1_27b = 98v with the v2 body run_s1_orch2.sh (node-local weights and caches, ninja / CUDA build env).' \
    $D/98v_cbd1s1_27b.sh > $D/98v2_cbd1s1_27b.sh
grep -q '^B=$X/run_s1_orch2.sh$' $D/98v2_cbd1s1_27b.sh && grep -q '^ME=98v2_cbd1s1_27b$' $D/98v2_cbd1s1_27b.sh
tr -d '\r' < $D/98v2_cbd1s1_27b.sh > $S/.98v2_cbd1s1_27b.sh.new && chmod 755 $S/.98v2_cbd1s1_27b.sh.new \
  && bash -n $S/.98v2_cbd1s1_27b.sh.new && mv $S/.98v2_cbd1s1_27b.sh.new $S/98v2_cbd1s1_27b.sh
md5sum $S/98v2_cbd1s1_27b.sh $D/run_s1_orch2.sh | tee $D/MD5_v2.txt
grep -l $'\r' $S/98v2_cbd1s1_27b.sh $D/run_s1_orch2.sh && echo "CR FOUND" || echo "no CR"
ls $S | tail -4
