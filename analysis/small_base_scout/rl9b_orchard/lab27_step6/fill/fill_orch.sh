#!/bin/bash
# coordinator 12-13 19:0x: install Orchard's run-2 list (fill_build.py) by temp name + mv, rewrite MD5SUMS_t1c, and hold
# drc's g27 units of T1pub_6043..6062 that Orchard has no done marker for (drc runs them; claims with job "-" and an
# mtime 12 h ahead are never stale to lab27_collect_t1c.py; the unit is skipped by its done marker once the node sync
# copies drc's marker into run/done).
set -euo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; X=$L/t1c; F=$L/s6fill
cd $F
/usr/bin/rclone copy gdrive:dopt_backup/lab27/s6_fill/states_rest_after375.jsonl $F/ -q
[ "$(md5sum < states_rest_after375.jsonl | cut -c1-32)" = a0e02660a62d7bfe7d021bce388d63e7 ] || { echo "ABORT: rest md5"; exit 2; }
echo "pool2 md5: $(md5sum < $X/pool2/pool.jsonl | cut -c1-32)"
python3 $F/fill_build.py $X $F/states_rest_after375.jsonl $F/states_orch.fill.jsonl
[ -e $X/states_orch.k293.jsonl ] || cp -p $X/states_orch.jsonl $X/states_orch.k293.jsonl
cp -p $X/MD5SUMS_t1c $X/MD5SUMS_t1c.pre_fill
cp $F/states_orch.fill.jsonl $X/.states_orch.fill.tmp && mv $X/.states_orch.fill.tmp $X/states_orch.jsonl
new=$(md5sum < $X/states_orch.jsonl | cut -c1-32)
sed "s/^[0-9a-f]\{32\}  states_orch.jsonl\$/$new  states_orch.jsonl/" $X/MD5SUMS_t1c > $X/.MD5SUMS_t1c.fill.tmp
grep -q "^$new  states_orch.jsonl\$" $X/.MD5SUMS_t1c.fill.tmp || { echo "ABORT: MD5SUMS line"; exit 2; }
mv $X/.MD5SUMS_t1c.fill.tmp $X/MD5SUMS_t1c
(cd $X && md5sum -c --quiet MD5SUMS_t1c) && echo "MD5SUMS_t1c ok"
held=0
for o in $(seq 6043 6062); do
  for j in 0 1; do
    u=T1pub_${o}__g27_$j
    [ -e $X/run/done/$u.json ] && continue
    [ -e $X/run/claims/$u ] && { echo "claim already present: $u"; continue; }
    printf '{"job": "-", "restart": 0, "host": "drc-hold", "pid": 0, "tag": "drc_inflight_hold_1913", "t": %s}\n' "$(date +%s)" > $X/run/claims/$u
    touch -d '+12 hours' $X/run/claims/$u; held=$((held + 1)); echo "held: $u"
  done
done
echo "$(date '+%F %T') states_orch.jsonl = 237 extra states (orders 7000-7236, taken from the far end) + the 293 + drc's T1pub_6043..6062 (550 states; md5 $new); drc's cs3 run skips 6043..6062 (hzn1 flag on drc), Orchard holds drc's $held unfinished g27 units of them; stage 84 run 2 reads it; MD5SUMS_t1c rewritten (coordinator 12-13 19:0x)" | tee -a $X/logs/resplit.log
