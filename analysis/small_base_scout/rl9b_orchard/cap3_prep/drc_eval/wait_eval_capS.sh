#!/bin/bash
# drc waiter for a capability stage's held-out measurement at seeds 0-2 (cap2: coordinator 12-08 21:35; cap3: 12-09 08:20).
# wait_eval_cap1.sh's steps with STAGE / N, plus AFTER=<stage>: wait until that stage's waiter (and so its measurement) has
# ended, so cap3's three seeds queue behind cap2's.
#   0. AFTER set: wait while the pid in logs/wait_eval_$AFTER.pid is alive;
#   1. wait for expected/ckpt_capN.md5 + .src on Drive (rl9beval_expected/, written last by Orchard's
#      dopt_b1_9b/cap3_prep/eval/gcopy_capS.sh after the stage's final checkpoint, N = 44 / 68);
#   2. wait until no other rl9beval measurement script (rl9beval/eval_*.sh) is running;
#   3. if $E has < 30 GB free, remove merged dirs of finished measurements (meas_*/EVAL_DONE present; rebuilt from the kept
#      adapter if needed), oldest first, until 30 GB are free (wait_eval_cap1.sh's rule);
#   4. STAGE=$STAGE N=$N eval_rl9b_capS.sh (takes gpu4.lock itself; seeds 0-2; three-seed tables).
set -uo pipefail
E=/home/wxu/dopt_9b/rl9beval; D=gdrive:dopt_backup/orchard/project/dopt_b1_9b/rl9beval_expected
STAGE=${STAGE:?STAGE unset}; N=${N:?N unset}; AFTER=${AFTER:-}
mkdir -p $E/logs $E/expected
echo $$ > $E/logs/wait_eval_$STAGE.pid
log() { echo "$(date '+%F %T') [wait_$STAGE] $*" >> $E/logs/wait_cap.log; }
log "start: $STAGE step $N${AFTER:+, after the $AFTER waiter}"
if [ -n "$AFTER" ]; then
  P=$(cat $E/logs/wait_eval_$AFTER.pid 2>/dev/null)
  while [ -n "$P" ] && kill -0 $P 2>/dev/null; do sleep 300; done
  log "$AFTER's waiter (pid ${P:-none}) has ended"
fi
log "$STAGE step $N: waiting for $D/ckpt_cap$N.md5"
until [ -s $E/expected/ckpt_cap$N.md5 ] && [ -s $E/expected/ckpt_cap$N.src ]; do
  rclone copy $D/ckpt_cap$N.src $E/expected/ --contimeout 30s --timeout 120s > /dev/null 2>&1
  rclone copy $D/ckpt_cap$N.md5 $E/expected/ --contimeout 30s --timeout 120s > /dev/null 2>&1
  [ -s $E/expected/ckpt_cap$N.md5 ] && [ -s $E/expected/ckpt_cap$N.src ] || sleep 300
done
log "$STAGE step $N: trigger on drc (source $(head -1 $E/expected/ckpt_cap$N.src))"
while pgrep -u $(id -u) -f 'rl9beval/eval_' > /dev/null; do sleep 300; done
log "no other rl9beval measurement running"
for m in $(ls -dtr $E/merged_g* $E/merged_cap* 2>/dev/null); do
  FREE=$(df -BG --output=avail $E | tail -1 | tr -dc 0-9); [ "$FREE" -ge 30 ] && break
  t=${m##*/merged_}
  if [ -f $E/meas_rl9b_$t/EVAL_DONE ] && [ -s $m/MERGE.json ]; then
    rm -rf $m && log "removed $m (its measurement meas_rl9b_$t is done; rebuilt from adapters/ if needed); ${FREE} GB were free"
  fi
done
log "$STAGE step $N: $(df -BG --output=avail $E | tail -1 | tr -d ' ') free; starting eval_rl9b_capS.sh"
STAGE=$STAGE N=$N bash $E/eval_rl9b_capS.sh
log "$STAGE step $N: eval_rl9b_capS.sh ended rc=$?"
