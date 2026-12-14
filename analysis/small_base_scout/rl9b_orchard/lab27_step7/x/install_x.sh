#!/bin/bash
# lab27 T1pub extra states, Orchard part (coordinator 12-14 10:0x): install of stage 93 (93_lab27t1cx_9b.sh) behind stage 92.
# New files only (login node, file operations only):
#   lab27/t1c/states_orch_x.jsonl  = states_orch.jsonl's lines of orders 7180-7236 in order (57 states; must equal drc's
#                                    states_drc_split.jsonl lines 263-319, md5 457dffae)
#   lab27/t1c/lab27_chain_t1cx.sh  = lab27_chain_t1c.sh with STATES -> states_orch_x.jsonl, tag t1cxchain, MD5SUMS_t1cx
#   lab27/t1c/MD5SUMS_t1cx         = MD5SUMS_t1c with the chain and list lines replaced by the new chain and list
#   dopt_sft/stages/93_lab27t1cx_9b.sh (temp name + mv)
set -euo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; X=$L/t1c; U=$L/s7up/x; D=$W/dopt_sft
cd $U && sed -i 's/\r$//' *.sh
for f in $X/states_orch_x.jsonl $X/lab27_chain_t1cx.sh $X/MD5SUMS_t1cx $D/stages/93_lab27t1cx_9b.sh; do
  [ -e $f ] && { echo "ABORT: $f exists"; exit 1; }
done
ls $D/stages | grep -qE '^(9[3-9]|[1-9][0-9][0-9])_' && { echo "ABORT: a stage numbered 93 or above exists"; ls $D/stages | tail -4; exit 1; }
(cd $X && md5sum -c --quiet MD5SUMS_t1c) || { echo "ABORT: MD5SUMS_t1c"; exit 2; }
python3 -I -c '
import json, sys
L = [l for l in open(sys.argv[1], encoding="utf-8") if l.strip() and 7180 <= json.loads(l)["order"] <= 7236]
L.sort(key=lambda l: json.loads(l)["order"])
assert len(L) == 57 and all(json.loads(l).get("hzn1") is None for l in L)
open(sys.argv[2], "w", encoding="utf-8", newline="").write("".join(L))' $X/states_orch.jsonl $X/.states_orch_x.tmp
[ "$(md5sum < $X/.states_orch_x.tmp | cut -d' ' -f1)" = 457dffae9402858e64aea6a624e22035 ] || { echo "ABORT: list md5"; rm -f $X/.states_orch_x.tmp; exit 2; }
mv $X/.states_orch_x.tmp $X/states_orch_x.jsonl
sed -e '1a # lab27 T1pub extra states, Orchard part (coordinator 12-14 10:0x; stage 93): this script with STATES = lab27/t1c/states_orch_x.jsonl (orders 7180-7236, 57 states, md5 457dffae), tag t1cxchain and input check MD5SUMS_t1cx (install_x.sh); everything else unchanged.' \
    -e 's#^STATES=\$X/states_orch\.jsonl$#STATES=$X/states_orch_x.jsonl#' -e 's#^TAG=t1cchain#TAG=t1cxchain#' \
    -e '/^#/!s/MD5SUMS_t1c\b/MD5SUMS_t1cx/g' $X/lab27_chain_t1c.sh > $X/.chain_x.tmp
diff $X/lab27_chain_t1c.sh $X/.chain_x.tmp > $U/lab27_chain_t1cx.diff || true
n=$(grep -c '^>' $U/lab27_chain_t1cx.diff)
[ "$n" -eq 5 ] || { echo "ABORT: $n changed lines in the chain copy, 5 expected"; cat $U/lab27_chain_t1cx.diff; rm -f $X/.chain_x.tmp; exit 3; }
bash -n $X/.chain_x.tmp
mv $X/.chain_x.tmp $X/lab27_chain_t1cx.sh
(cd $X && { grep -vE '  (lab27_chain_t1c\.sh|states_orch\.jsonl)$' MD5SUMS_t1c; md5sum lab27_chain_t1cx.sh states_orch_x.jsonl; } > .MD5SUMS_t1cx.tmp \
   && mv .MD5SUMS_t1cx.tmp MD5SUMS_t1cx && md5sum -c --quiet MD5SUMS_t1cx && echo "MD5SUMS_t1cx ok ($(wc -l < MD5SUMS_t1cx) files)")
bash -n $U/93_lab27t1cx_9b.sh
cp $U/93_lab27t1cx_9b.sh $D/stages/.93_lab27t1cx_9b.tmp && chmod +x $D/stages/.93_lab27t1cx_9b.tmp && mv $D/stages/.93_lab27t1cx_9b.tmp $D/stages/93_lab27t1cx_9b.sh
cp $U/93_lab27t1cx_9b.sh $X/93_lab27t1cx_9b.sh.installed
echo "=== $(date '+%F %T') [install_x] states_orch_x.jsonl (57 states, orders 7180-7236, md5 457dffae), lab27_chain_t1cx.sh, MD5SUMS_t1cx; stage 93_lab27t1cx_9b.sh installed (coordinator 12-14 10:0x)" >> $X/logs/resplit.log
cat $U/lab27_chain_t1cx.diff
echo "installed 93_lab27t1cx_9b.sh $(date '+%F %T') md5 $(md5sum < $D/stages/93_lab27t1cx_9b.sh | cut -c1-8); chain copy md5 $(md5sum < $X/lab27_chain_t1cx.sh | cut -c1-8); list md5 $(md5sum < $X/states_orch_x.jsonl | cut -c1-8)"
ls $D/stages | tail -4
