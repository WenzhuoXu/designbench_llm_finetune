#!/bin/bash
# fix_ep_ek.sh (12-27, after install_ek.sh and fix_workers_ek.sh): the installed tlc17b_ek runs a failed episode again, stops when it fails twice, and reads
# complete sets only (ep_state.py, measure, eval, readouts, a8). Each file by temp name + mv, MD5_stage.txt last; the stage has not started.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; HERE=$(cd $(dirname $0) && pwd); D=$R9/tlc17b_ek
[ ! -e $R9/tlc17b_eval ] || { echo "$R9/tlc17b_eval exists: the measurement has started"; exit 1; }
cd $D; md5sum -c --quiet MD5_stage.txt
cp measure_orch_tlc17b.sh .m.tmp
perl -0pi -e '
  s{(# tlc17b_ek \(12-27\): SEEDS_[^\n]*\n)}{$1# An episode that ended through ep.fail, or left no file, is run again by the client (same problem, seed and id, from its last checkpoint); one that\n# fails twice ends its family, and the script ends with code 7 and STOPPED.txt (ep_state.py; counts in state/<arm>_<family>.fails).\n} or die "1";
  s{(LAST_PHASE=[^\n]*\n)}{$1CK=\$(cd \$(dirname \$0) && pwd)\nfor A in \$ARMS; do for F in \$FAMS; do rm -f \$M/state/\${A}_\$F.bad; done; done; rm -f \$M/STOPPED.txt\n} or die "2";
  s{      if \[ \$rc -eq 0 \]; then\n        touch}{      ES=0
      if [ \$rc -eq 0 ]; then
        \$HPY -I \$CK/ep_state.py \$M/runs/\$A/episodes_\$F/\$ARM_METHOD \$(pf \$F) 0-\$((\$(nseed \$F \$NS) - 1)) > \$M/state/\${A}_\$F.open 2>&1 || ES=\$?
      fi
      if [ \$ES -ne 0 ]; then
        cat \$M/state/\${A}_\$F.open >> \$M/state/\${A}_\$F.fails
        TW=\$(cut -d" " -f1 \$M/state/\${A}_\$F.open | while read -r e; do
               n=\$(cut -d" " -f1 \$M/state/\${A}_\$F.fails | grep -cxF -- "\$e"); [ \$n -lt 2 ] || grep -F -- "\$e " \$M/state/\${A}_\$F.open; done | paste -sd";")
        if [ -n "\$TW" ] || [ \$ES -ne 3 ]; then
          touch \$M/state/\${A}_\$F.bad
          echo "\$F: \${TW:+failed twice: \$TW}\$([ \$ES -eq 3 ] || echo " ep_state.py exit \$ES")" >> \$M/STOPPED.txt; log "\$A \$F: failed twice; stopped: \$TW"
        else log "\$A \$F: run again: \$(paste -sd";" \$M/state/\${A}_\$F.open | cut -c1-2000)"; fi
      elif [ \$rc -eq 0 ]; then
        touch} or die "3";
  s{(\{ touch \$M/state/\$\{A\}_\$F\.bad;) (log "\$A \$F: 3 client failures; stopped")}{$1 echo "\$F: 3 client failures" >> \$M/STOPPED.txt; $2} or die "4";
  s{\nlog "done"\n}{\nfor F in \$FAMS; do [ ! -f \$M/state/\$F.bad ] || echo "\$F: problem file or solver check (logs/\$F.check.log)" >> \$M/STOPPED.txt; done\n[ ! -s \$M/STOPPED.txt ] || { log "ABORT: \$(paste -sd";" \$M/STOPPED.txt)"; exit 7; }\nlog "done"\n} or die "5";' .m.tmp
diff measure_orch_tlc17b.sh .m.tmp || true
md5sum < .m.tmp | cut -d' ' -f1 > .h.tmp
for f in ep_state.py readouts_tlc17b.sh eval_tlc17b.sh a8_tlc17b.py; do cp $HERE/tlc17b_ek/$f .n.$f; done
! grep -l $'\r' .m.tmp .n.* || { echo "CR in a file"; exit 1; }
for f in .m.tmp .n.*.sh; do bash -n $f; done; chmod +x .m.tmp .n.*.sh
for f in ep_state.py readouts_tlc17b.sh eval_tlc17b.sh a8_tlc17b.py; do mv .n.$f $f; done
mv .m.tmp measure_orch_tlc17b.sh; mv .h.tmp measure_orch_tlc17b.sh.md5
md5sum $(ls | grep -v -e MD5_stage -e T1PUB_SEEDS) > .s.tmp; mv .s.tmp MD5_stage.txt; md5sum -c --quiet MD5_stage.txt && echo ok
cat MD5_stage.txt; cat T1PUB_SEEDS
