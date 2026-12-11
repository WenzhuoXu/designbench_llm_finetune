#!/bin/bash
# Back up every completed B1 checkpoint to Google Drive (md5-checked, local copy kept), once each.
#   ckpt_backup_loop.sh RUN_DIR CKPT_DIR TRAINER_PID DRIVE_DIR
# 9B overlay (12-05 evening): dopt_b1/impl's copy (md5 7b2eb690) writes to the fixed Drive folder
# orchard/project/dopt_b1/run1, the 27B run's. Here the Drive folder is the 4th argument (b1_stage_9b.sh passes
# orchard/project/dopt_b1_9b/<run>); it has no default, and a folder under orchard/project/dopt_b1/ is refused.
# Started by the stage beside the trainer; ends when the trainer is gone. veRL keeps only the last two
# checkpoints on disk, and /project/community is wiped periodically, so Drive holds the history.
RUN=$1; CK=$2; TP=$3; DREL=${4:-}
[ -n "$DREL" ] || { echo "$(date '+%F %T') ABORT: no Drive folder (4th argument)"; exit 2; }
case "$DREL/" in
  orchard/project/dopt_b1/*) echo "$(date '+%F %T') ABORT: $DREL is the 27B run's Drive folder"; exit 2 ;;
esac
LIST=$RUN/ckpt_backed.list; touch $LIST
REL=$DREL/$(basename $CK)
echo "$(date '+%F %T') backing up $CK -> gdrive:dopt_backup/$REL (progress.jsonl -> $DREL/progress.jsonl)"
while kill -0 $TP 2>/dev/null; do
  N=$(cat $CK/latest_checkpointed_iteration.txt 2>/dev/null)
  if [ -n "$N" ] && [ -d $CK/global_step_$N/actor ] && ! grep -qx "$N" $LIST; then
    if ~/bin/gbk.sh $CK/global_step_$N $REL/global_step_$N keep | grep -q 'check=ok'; then
      echo "$N" >> $LIST; echo "$(date '+%F %T') step $N backed up"
      ~/bin/gbk.sh $RUN/progress.jsonl $DREL/progress.jsonl keep > /dev/null 2>&1
    else
      echo "$(date '+%F %T') step $N backup did not pass the check; retry next round"
    fi
  fi
  sleep 300
done
# cap2 (12-08 21:35): one more round after the trainer is gone, so the checkpoint written just before it ended (the hard
# cap's last update, or a STOP_REQUEST / USR1 stop) is on Drive too; at most three tries, 60 s apart.
for try in 1 2 3; do
  N=$(cat $CK/latest_checkpointed_iteration.txt 2>/dev/null)
  { [ -z "$N" ] || [ ! -d $CK/global_step_$N/actor ] || grep -qx "$N" $LIST; } && break
  if ~/bin/gbk.sh $CK/global_step_$N $REL/global_step_$N keep | grep -q 'check=ok'; then
    echo "$N" >> $LIST; echo "$(date '+%F %T') step $N backed up (after the trainer ended)"
    ~/bin/gbk.sh $RUN/progress.jsonl $DREL/progress.jsonl keep > /dev/null 2>&1
    break
  fi
  echo "$(date '+%F %T') step $N backup did not pass the check (after the trainer ended, try $try)"
  sleep 60
done
