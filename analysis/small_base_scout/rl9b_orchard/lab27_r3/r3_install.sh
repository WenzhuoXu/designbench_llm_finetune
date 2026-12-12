#!/bin/bash
# lab27 round 3 shared with drc (coordinator 12-12): bundle for drc, Orchard sync, ORDER_REVERSE, comment lines, MD5SUMS_r3.
set -euo pipefail
L=/project/community/wxu2/dopt_b1_9b/lab27; S2=$L/step2; B=$L/r3_drc_bundle
cd $L/r3_upload && sed -i 's/\r$//' *.sh *.md
mkdir -p $B $L/tools
cp lab27_drc_r3.sh sync_drc_r3.sh README.md $B/ && cp $L/states_lab27_r3.jsonl $B/
cp sync_orchard_r3.sh $L/tools/.sync_orchard_r3.sh.tmp && mv $L/tools/.sync_orchard_r3.sh.tmp $L/tools/sync_orchard_r3.sh
chmod +x $B/*.sh $L/tools/sync_orchard_r3.sh
(cd $B && md5sum lab27_drc_r3.sh states_lab27_r3.jsonl > .m && echo "$(md5sum < $L/lab27_collect.py | cut -c1-32)  lab27_collect.py" | cat - .m > MD5SUMS_r3 && rm .m)
L2C='# lab27 ROUND 3 (coordinator 12-11 23:10 item 3; shared with drc, coordinator 12-12): lab27_chain_r2.sh with run3, states_lab27_r3.jsonl (lab27_draw_r3.py, T4 only, disjoint from rounds 1-2), tag r3chain, MD5SUMS_r3. Shared with drc as in round 2: order back to front (run3/ORDER_REVERSE), drc front to back; done markers through Drive (tools/sync_orchard_r3.sh, drc sync_drc_r3.sh). The round-2 comments below read run3 for run2.'
awk -v l="$L2C" 'NR==2{print l; next}{print}' $L/lab27_chain_r3.sh > $L/.lab27_chain_r3.sh.tmp && mv $L/.lab27_chain_r3.sh.tmp $L/lab27_chain_r3.sh && chmod +x $L/lab27_chain_r3.sh
L74='# lab27 ROUND 3 (coordinator 12-12: after stage 73, shared with drc): 71_lab27r2_9b.sh with run2 -> run3, lab27_chain_r2.sh -> lab27_chain_r3.sh, 71 -> 74. Stop without loss: touch lab27/run3/STOP (the stage exits 0 and the chain moves on).'
awk -v l="$L74" 'NR==2{print l; next}{print}' $S2/74_lab27r3_9b.sh > $S2/.74.tmp && mv $S2/.74.tmp $S2/74_lab27r3_9b.sh && chmod +x $S2/74_lab27r3_9b.sh
bash -n $L/lab27_chain_r3.sh && bash -n $S2/74_lab27r3_9b.sh
(cd $L && md5sum lab27_collect.py lab27_draw_r3.py states_lab27_r3.jsonl lab27_chain_r3.sh > .MD5SUMS_r3.new && mv .MD5SUMS_r3.new MD5SUMS_r3 && md5sum -c --quiet MD5SUMS_r3 && echo r3_md5ok)
(cd $B && md5sum lab27_drc_r3.sh sync_drc_r3.sh states_lab27_r3.jsonl MD5SUMS_r3 README.md > BUNDLE_MD5SUMS && md5sum -c --quiet MD5SUMS_r3 && echo bundle_md5ok)
touch $L/run3/ORDER_REVERSE
nohup setsid bash $L/tools/sync_orchard_r3.sh >> $L/tools/sync_orchard_r3.log 2>&1 < /dev/null &
sleep 2; pgrep -f "tools/sync_orchard_r3.sh" | head -2
cat $B/MD5SUMS_r3 $B/BUNDLE_MD5SUMS; md5sum $L/lab27_chain_r3.sh $S2/74_lab27r3_9b.sh; ls -la $L/run3 $B
rm -rf $L/r3_upload
