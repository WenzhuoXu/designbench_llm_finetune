#!/bin/bash
# exr1: waits (at most 4 h) for stage 98m_evaltxr1_9b to end, then runs the section-3 rule (start_rule_exr1.py) on its
# tables into dopt_b1_9b/exr1 (START.env, VARIANT.yaml with confirmed false, START_RULE.json) and writes
# exr1_prep/REFS_exr1.env. The stage itself waits for exr1_prep/CONFIRMED and GO (the coordinator's confirmation).
#   srun --overlap --jobid <chain job> -n 1 -c 1 nice -n 19 bash watch_98m.sh
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/exr1_prep; S=$W/dopt_sft/stages
for i in $(seq 1 480); do
  [ -e $S/98m_evaltxr1_9b.done ] || [ -e $S/98m_evaltxr1_9b.failed ] && break
  sleep 30
done
c=0; [ -e $S/98m_evaltxr1_9b.done ] && c=1
echo "$(date '+%F %T') 98m ended (done=$c); running the section-3 rule on $R9/txr1_eval/tables"
python3 $X/start_rule_exr1.py $R9/txr1_eval/tables $R9/exr1 --sa txr1g19 --ref pkb1g18 --complete $c
python3 $X/make_eval_exr1.py refs
echo "$(date '+%F %T') rule written: $R9/exr1/START_RULE.json"
