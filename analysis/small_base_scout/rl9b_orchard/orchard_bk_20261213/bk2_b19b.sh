#!/bin/bash
# Orchard pre-wipe, part 2 (coordinator 12-13 04:5x). On the chain node (srun --overlap --jobid 185083). Copies only.
#  1. stage 80's meas (lab27/step4/work/meas) -> gdrive .../orchard/home/lab27s4/meas (as steps 2-3).
#  2. raw records of the ended RL stages, each directory by gbk.sh (md5-checked, cluster copy kept):
#     rollouts_gpg and fallback of run1 run2 run2k cap1 cap2 cap3 cap4v cap5fv; vf of cap4v cap5fv cap5fv2
#     -> gdrive:dopt_backup/orchard/project/dopt_b1_9b/<run>/<dir>.
set -uo pipefail
R9=/project/community/wxu2/dopt_b1_9b; O=$HOME/bk_b19b_20261213; REL=orchard/project/dopt_b1_9b
log() { echo "$(date '+%F %T') $*" | tee -a $O/LOG2.txt; }
log "start on $(hostname -s); /project/community free $(df -h /project/community | tail -1 | awk '{print $4}')"
[ -e /project/community/wxu2/dopt_sft/stages/80_evallab27s4_9b.done ] && ~/bin/gbk.sh $R9/lab27/step4/work/meas orchard/home/lab27s4/meas keep >> $O/LOG2.txt 2>&1
for r in run1 run2 run2k cap1 cap2 cap3 cap4v cap5fv; do for d in rollouts_gpg fallback; do
  [ -d $R9/$r/$d ] && ~/bin/gbk.sh $R9/$r/$d $REL/$r/$d keep >> $O/LOG2.txt 2>&1
done; done
for r in cap4v cap5fv cap5fv2; do [ -d $R9/$r/vf ] && ~/bin/gbk.sh $R9/$r/vf $REL/$r/vf keep >> $O/LOG2.txt 2>&1; done
grep -E "DONE .*check=" $O/LOG2.txt | sed 's#/project/community/wxu2/dopt_b1_9b/##' | awk '{print $4, $5, $6, $7}' > $O/BK2_SUMMARY.txt
log "end: checked ok $(grep -c 'check=ok' $O/BK2_SUMMARY.txt) of $(wc -l < $O/BK2_SUMMARY.txt)"
touch $O/BK2_DONE
