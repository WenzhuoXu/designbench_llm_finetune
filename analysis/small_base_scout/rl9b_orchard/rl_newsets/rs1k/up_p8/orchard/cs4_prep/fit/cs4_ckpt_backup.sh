#!/bin/bash
# cs4 (path stage 16): while the trainer runs, every complete checkpoint whose step is a multiple of 50 goes to gdrive:dopt_backup/orchard/project/dopt_b1_9b/cs4/fit_ckpt/step_N
# (gbk.sh, md5-checked, local copy kept); lab27 step 8's loop with cs4's paths, started by cs4_fit.sh with its own pid, ends with it.
# Restore after a loss: copy the newest Drive step_N back to cs4/fit/work/run/ckpt/step_N; the stage resumes from it.
set -uo pipefail
W=/project/community/wxu2; T=$W/dopt_b1_9b/cs4/fit/work; CK=$T/run/ckpt; EVERY=${EVERY:-50}
PARENT=${1:?parent pid}; LIST=$T/ckpt_backed.list; touch $LIST
export RCLONE=/usr/bin/rclone
while kill -0 $PARENT 2>/dev/null && [ ! -e $T/run/DONE ]; do
  for d in $(ls -d $CK/step_* 2>/dev/null | grep -v '\.tmp$' | sort -t_ -k2 -n); do
    n=${d##*_}; n=$((10#$n))
    [ $n -gt 0 ] && [ $((n % EVERY)) -eq 0 ] || continue
    grep -qx "$n" $LIST && continue
    [ -e $d/COMPLETE ] || continue
    if ~/bin/gbk.sh $d orchard/project/dopt_b1_9b/cs4/fit_ckpt/$(basename $d) keep 2>&1 | grep -q 'check=ok'; then
      echo "$n" >> $LIST; echo "$(date '+%F %T') step $n on Drive ($(du -sm $d | cut -f1) MB)"
    else
      echo "$(date '+%F %T') step $n: push did not pass the check; retried next round"
    fi
  done
  sleep 120
done
