#!/bin/bash
# Recovery 12-14: while stage 94 (lab27 step 7 training) runs, every complete checkpoint whose step is a multiple of
# EVERY (default 50) goes to gdrive:dopt_backup/recovery_20261214/lab27/step7/ckpt/step_N (gbk.sh, md5-checked, local
# copy kept). Reads the run directory only; ends when TRAIN_DONE appears or the stage's .done / .failed marker is written.
# Restore after a loss: copy the newest Drive step_N back to lab27/step7/work/run/ckpt/step_N; the stage resumes from it.
set -uo pipefail
W=/project/community/wxu2; S7=$W/dopt_b1_9b/lab27/step7; CK=$S7/work/run/ckpt; HS=$HOME/dopt_stack; EVERY=${EVERY:-50}
DS=$W/dopt_sft/stages; LIST=$HS/s7_ckpt_backed.list; touch $LIST
echo "$(date '+%F %T') loop start: $CK -> recovery_20261214/lab27/step7/ckpt (every $EVERY steps)"
while [ ! -e $S7/work/TRAIN_DONE ] && [ ! -e $DS/94_lab27s7_train_9b.done ] && [ ! -e $DS/94_lab27s7_train_9b.failed ]; do
  for d in $(ls -d $CK/step_* 2>/dev/null | grep -v '\.tmp$' | sort -t_ -k2 -n); do
    n=${d##*_}; n=$((10#$n))
    [ $((n % EVERY)) -eq 0 ] || continue
    grep -qx "$n" $LIST && continue
    if ~/bin/gbk.sh $d recovery_20261214/lab27/step7/ckpt/$(basename $d) keep 2>&1 | grep -q 'check=ok'; then
      echo "$n" >> $LIST; echo "$(date '+%F %T') step $n on Drive ($(du -sm $d | cut -f1) MB)"
    else
      echo "$(date '+%F %T') step $n: push did not pass the check; retried next round"
    fi
  done
  sleep 120
done
echo "$(date '+%F %T') loop end (the stage's own end pushes keep/ and rows/ to orchard/home/lab27s7)"
