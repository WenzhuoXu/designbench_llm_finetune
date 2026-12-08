#!/bin/bash
# run2 step-N held-out measurement, Orchard side, v2 (coordinator 20:04 12-07).
# run2's own Drive backup loop backs up only the checkpoint that is latest when it looks, and its uploads slowed to
# ~70 min per checkpoint, so it skips steps; veRL deletes a checkpoint two saves later (~75 min). This watcher makes the
# step-N measurement independent of that loop:
#   1. wait until run2 has finished writing global_step_N (latest_checkpointed_iteration.txt >= N; veRL writes it after
#      the checkpoint files);
#   2. md5 the 6 actor files the step-24 pipeline uses (4 model shards, lora_train_meta.json, fsdp_config.json) from the
#      originals, copy them to $C (outside run2) and check the copy against those md5s;
#   3. upload the copy to gdrive:dopt_backup/$DREL/gN/actor (gbk.sh, md5-checked against Drive);
#   4. put ckpt_gN.md5 (md5s of the originals) on Drive last: it is the drc waiter's trigger.
# If the step-N files were deleted before this watcher copied them, it uses the backup loop's Drive copy when N is in
# ckpt_backed.list (md5s read from that copy, which the loop checked against the originals); otherwise exit 5.
# Reads run2 only. Writes $O and $C. Runs on the Orchard login node (setsid nohup): preempt/advanced start estimates on
# 12-07 20:15 were 12-09 15:15 and 12-08 14:19, after step N's ~75 min on disk.
# Exit 0 done, 3 md5/copy failed, 4 Drive upload failed, 5 step N missed.
set -uo pipefail
N=${N:-60}
R=/project/community/wxu2/dopt_b1_9b/run2; CK=$R/ckpt_gpg; A=$CK/global_step_$N/actor
O=/project/community/wxu2/dopt_b1_9b/rl9beval_expected
C=$HOME/rl9beval_copy/g$N/actor
DREL=orchard/project/dopt_b1_9b/rl9beval_expected
CKD=gdrive:dopt_backup/orchard/project/dopt_b1_9b/run2/ckpt_gpg/global_step_$N/actor
FILES="model_world_size_4_rank_0.pt model_world_size_4_rank_1.pt model_world_size_4_rank_2.pt model_world_size_4_rank_3.pt lora_train_meta.json fsdp_config.json"
M=$O/ckpt_g$N.md5
log() { echo "$(date '+%F %T') [g${N}cp] $*"; }
have_all() { local f; for f in $FILES; do [ -s $1/$f ] || return 1; done; }
mkdir -p $O $(dirname $C)
log "start on $(hostname -s) pid $$"
SRC=copy
if [ -s $M.orig ] && (cd $C 2>/dev/null && md5sum -c --quiet $M.orig >/dev/null 2>&1); then
  log "copy in $C already matches $M.orig"
else
  log "waiting for run2 to finish writing global_step_$N"
  while :; do
    L=$(cat $CK/latest_checkpointed_iteration.txt 2>/dev/null); L=${L//[^0-9]/}
    if [ -n "$L" ] && [ "$L" -ge "$N" ]; then
      if have_all $A; then
        if (cd $A && md5sum $FILES) > $M.orig.tmp 2>/dev/null && [ "$(wc -l < $M.orig.tmp)" -eq 6 ]; then
          rm -rf $C.tmp; mkdir -p $C.tmp
          if (cd $A && cp -p $FILES $C.tmp/) && (cd $C.tmp && md5sum -c --quiet $M.orig.tmp); then
            rm -rf $C; mv $C.tmp $C; mv $M.orig.tmp $M.orig
            log "global_step_$N (latest = $L) copied to $C; copy md5 = originals"
            break
          fi
        fi
        log "md5/copy of global_step_$N did not complete; retry"; sleep 20; continue
      fi
      if [ "$L" -gt "$N" ]; then SRC=loop; break; fi
    fi
    sleep 60
  done
fi
if [ $SRC = loop ]; then
  log "global_step_$N's local files were gone before the copy (latest = $L)"
  grep -qx "$N" $R/ckpt_backed.list 2>/dev/null || { log "ABORT: step $N is not in ckpt_backed.list either"; exit 5; }
  rclone md5sum $CKD --contimeout 30s --timeout 300s 2>/dev/null \
    | awk -v f=" $FILES " 'index(f, " " $2 " ") > 0' > $M.tmp
  [ "$(wc -l < $M.tmp)" -eq 6 ] && mv $M.tmp $M || { log "ABORT: md5 list from the loop's Drive copy incomplete"; exit 3; }
  log "md5s from the backup loop's Drive copy ($CKD)"
else
  export RCLONE_VERBOSE=1   # log this transfer's retries and their errors (no rclone config change)
  ok=0
  for i in 1 2 3 4 5; do
    ~/bin/gbk.sh $C $DREL/g$N/actor keep > $O/g${N}_upload_$i.log 2>&1
    grep -q 'check=ok' $O/g${N}_upload_$i.log && { ok=1; break; }
    log "upload try $i did not pass the check ($O/g${N}_upload_$i.log)"; sleep 120
  done
  unset RCLONE_VERBOSE
  [ $ok = 1 ] || { log "ABORT: Drive upload of $C failed"; exit 4; }
  log "on Drive: $DREL/g$N/actor ($(grep -E 'DONE' $O/g${N}_upload_$i.log | tail -1 | cut -c1-160))"
  cp $M.orig $M
fi
log "ckpt_g$N.md5: $(tr '\n' ' ' < $M)"
for i in 1 2 3 4 5; do
  ~/bin/gbk.sh $M $DREL/ckpt_g$N.md5 keep | grep -q 'check=ok' && { log "on Drive: $DREL/ckpt_g$N.md5 (drc trigger)"; exit 0; }
  sleep 60
done
log "ABORT: Drive upload of ckpt_g$N.md5 failed"; exit 4
