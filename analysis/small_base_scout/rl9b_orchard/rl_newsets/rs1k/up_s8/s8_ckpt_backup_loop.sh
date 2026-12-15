#!/bin/bash
# lab27 step 8 on Orchard: while the trainer runs, every complete checkpoint whose step is a multiple of EVERY (default
# 50) goes to gdrive:dopt_backup/lab27/step8/orchard_ckpt/step_N (gbk.sh, md5-checked, local copy kept). The recovery
# kit's loop of step 7 (~/dopt_stack/src/recovery/s7_ckpt_backup_loop.sh) with step 8's paths; started by
# lab27s8_train.sh with its own pid and ends with it, or when the run is done. Reads the run directory only.
# Restore after a loss: copy the newest Drive step_N back to lab27/step8/work/run/ckpt/step_N; the stage resumes from it.
set -uo pipefail
W=/project/community/wxu2; S8=$W/dopt_b1_9b/lab27/step8; T=${S8_WORK:-$S8/work}; CK=$T/run/ckpt; EVERY=${EVERY:-50}
PARENT=${1:?parent pid}; LIST=$T/ckpt_backed.list; touch $LIST
export RCLONE=/usr/bin/rclone
echo "$(date '+%F %T') loop start: $CK -> lab27/step8/orchard_ckpt (every $EVERY steps)"
while kill -0 $PARENT 2>/dev/null && [ ! -e $T/run/DONE ]; do
  for d in $(ls -d $CK/step_* 2>/dev/null | grep -v '\.tmp$' | sort -t_ -k2 -n); do
    n=${d##*_}; n=$((10#$n))
    [ $n -gt 0 ] && [ $((n % EVERY)) -eq 0 ] || continue
    grep -qx "$n" $LIST && continue
    [ -e $d/COMPLETE ] || continue
    if ~/bin/gbk.sh $d lab27/step8/orchard_ckpt/$(basename $d) keep 2>&1 | grep -q 'check=ok'; then
      echo "$n" >> $LIST; echo "$(date '+%F %T') step $n on Drive ($(du -sm $d | cut -f1) MB)"
    else
      echo "$(date '+%F %T') step $n: push did not pass the check; retried next round"
    fi
  done
  sleep 120
done
echo "$(date '+%F %T') loop end"
