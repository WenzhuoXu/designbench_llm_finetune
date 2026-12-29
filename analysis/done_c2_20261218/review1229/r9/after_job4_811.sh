#!/bin/bash
# Review 12-29 round 9, Task 9.6 (TASKS_round9.md; TRIGGER1_DECISION.md section 4): run Task 8.11 on drc GPU 4 as soon as Job 4 ends.
#   1. wait for rev1229/job4/ALL_DONE, then for run_job4.sh to exit (it holds gpu4.lock until it exits);
#   2. code/r8/seeds_ext_t4_27b.sh, unchanged (base 27B, the 10 present held-out T4 boards, seeds 3-8, finish at nice 19,
#      pairs fcr1g17 - 27b and cs3 - 27b on seeds 0-8 and 3-8);
#   3. task42.py over seeds 0-8 of fcr1g17, cs3 and base 27B on the ten boards (nice 19, CPU);
#   4. Drive copy (gbk.sh, md5-checked, local copy kept) of the 27B episodes, finishes and tables.
# Task 9.7's GPU driver (ext30_t4_baselines.sh) starts on GPU 4 when step 2 writes "GPU 4 released".
# Usage (detached): bash after_job4_811.sh
set -uo pipefail
D=/storage/wxu/done_c2; C=$D/code; J=$D/rev1229/job4; X=$D/seeds_ext; R9=$D/rev1229/r9; LOG=$R9/R9_LOG.txt
mkdir -p $R9/logs $R9/task42 $X/logs
log() { echo "$(date '+%F %T') [r9 9.6] $*" | tee -a $LOG; }
RJ="bash /storage/wxu/done_c2/rev1229/job4/run_job4.sh"
log "waiting for $J/ALL_DONE"
until [ -f $J/ALL_DONE ]; do
  pgrep -u wxu -fx "$RJ" > /dev/null || { sleep 30; [ -f $J/ALL_DONE ] && break; log "ABORT: run_job4.sh ended without ALL_DONE ($(tail -1 $J/RUN_LOG.txt))"; exit 2; }
  sleep 60
done
while pgrep -u wxu -fx "$RJ" > /dev/null; do sleep 15; done
log "Job 4 ended (ALL_DONE $(stat -c %y $J/ALL_DONE | cut -c1-19)); starting Task 8.11"
bash $C/r8/seeds_ext_t4_27b.sh > $X/logs/driver_T4_27b.out 2>&1
rc=$?
log "Task 8.11 driver exit $rc ($(tail -1 $X/RUN_LOG_T4_27b.txt))"
[ $rc -eq 0 ] && [ -f $X/T4_27b_DONE ] || { log "ABORT: Task 8.11 did not finish"; exit 3; }

source /storage/wxu/dopt/solvers/env.sh > /dev/null 2>&1; HPY=$DOPT_PY
cd $D
export BOARDS="0108 0051 0031 0024 0044 0018 0025 0057 0084 0091" T42_SEEDS="0 1 2 3 4 5 6 7 8"
export T42_TITLE="Task 4.2 counts, held-out T4, ten boards, seeds 0-8"
export T42_LINES="fcr1g17=seeds_ext/meas_fcr1g17_T4/runs/episodes_T4/fcr1_qwen35_9b_g17/T4_board_%s__s%d.jsonl=fcr1g17,fcr1g17_s35,fcr1g17_s68;cs3=seeds_ext/meas_cs3_T4/runs/sft/episodes_T4/cs3_qwen35_9b/T4_board_%s__s%d.jsonl=cs3,cs3_s35,cs3_s68;base27b=seeds_ext/meas_27b_T4/runs/episodes_T4/base_qwen38/T4_board_%s__s%d.jsonl=27b,27b_s35,27b_s68"
nice -n 19 env PYTHONPATH=code/pair3k:code:/storage/wxu/dopt/repo/harness $HPY $C/r9/task42.py data/T4.jsonl $R9/task42/task42_s0to8 \
  > $R9/logs/task42_s0to8.log 2>&1 && nice -n 19 $HPY $C/r9/agg42.py $R9/task42/task42_s0to8.json > $R9/task42/agg42_s0to8.md 2>> $R9/logs/task42_s0to8.log
log "task42 seeds 0-8 rc $? ($R9/task42/agg42_s0to8.md)"

for P in "$X/meas_27b_T4 xfer_rev1229/r9_t4_27b_9s/meas_27b_T4" "$D/meas_27b_s35 xfer_rev1229/r9_t4_27b_9s/meas_27b_s35" \
         "$D/meas_27b_s68 xfer_rev1229/r9_t4_27b_9s/meas_27b_s68" "$R9/task42 xfer_rev1229/r9_t4_27b_9s/task42"; do
  set -- $P; /home/wxu/bin/gbk.sh $1 $2 keep >> $R9/logs/gbk_96.log 2>&1; log "Drive $1 -> $2 rc $?"
done
mkdir -p $R9/t4_27b_tables
cp -p $X/tables/paired_T4_fin_27b_s*-8.* $X/tables/T4_27b_s*to8.json $D/tables/T4_27b_s35.json $D/tables/T4_27b_s68.json $R9/t4_27b_tables/ 2>> $LOG
/home/wxu/bin/gbk.sh $R9/t4_27b_tables xfer_rev1229/r9_t4_27b_9s/tables keep >> $R9/logs/gbk_96.log 2>&1; log "Drive tables rc $?"
touch $R9/T9_6_DONE
log "END 9.6"
