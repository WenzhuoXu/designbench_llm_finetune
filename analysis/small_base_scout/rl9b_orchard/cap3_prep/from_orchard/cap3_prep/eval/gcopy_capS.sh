#!/bin/bash
# gcopy_capS.sh (12-09, cap2 / cap3 held-out measurements) = cap1_eval/gcopy_cap1.sh with the stage as STAGE (cap2 STEPS=44,
# cap3 STEPS=68; read "cap1" below as $STAGE). Trigger file names stay ckpt_capN.{md5,src} (N = 44 / 68 is unique per stage).
# cap1 held-out measurement trigger, Orchard side (coordinator 12-08 20:35, item 7). For each N in $STEPS (the stop step: run after cap1/DONE exists, STEPS=$(cat ckpt_gpg/latest_checkpointed_iteration.txt)):
#   1. wait until cap1 has finished writing global_step_N (ckpt_gpg/latest_checkpointed_iteration.txt >= N; veRL writes
#      it after the checkpoint files); take the md5s of the 6 actor files the step-24 pipeline uses from the originals, and
#      copy them to $C (outside cap1) at once, checked against those md5s (veRL keeps two checkpoints, ~90 min);
#   2. source = cap1's own Drive backup (gdrive:.../cap1/ckpt_gpg/global_step_N/actor) as soon as N is in
#      cap1/ckpt_backed.list (written after gbk.sh check=ok against the local files); if it is not there 30 min after
#      the checkpoint was written, upload $C to rl9beval_expected/cap1_gN/actor (gbk.sh, md5-checked) and use that;
#   3. put ckpt_capN.src (the source folder), then ckpt_capN.md5 (md5s of the originals, the drc trigger) on Drive.
# If step N's files were gone before step 1 (watcher not running in time), the loop's Drive copy is used when N is in
# ckpt_backed.list (md5s read from it); otherwise step N is skipped (logged). Reads cap1 only; writes $O, $C.
# Runs on the Orchard login node (setsid nohup), as the run2k watcher did.
set -uo pipefail
STAGE=${STAGE:?STAGE (cap2 | cap3) unset}; STEPS=${STEPS:?STEPS (the stage stop step) unset}; LAG=${LAG:-1800}
RK=/project/community/wxu2/dopt_b1_9b/$STAGE; CK=$RK/ckpt_gpg
O=/project/community/wxu2/dopt_b1_9b/rl9beval_expected
DREL=orchard/project/dopt_b1_9b/rl9beval_expected
LOOPD=gdrive:dopt_backup/orchard/project/dopt_b1_9b/$STAGE/ckpt_gpg
FILES="model_world_size_4_rank_0.pt model_world_size_4_rank_1.pt model_world_size_4_rank_2.pt model_world_size_4_rank_3.pt lora_train_meta.json fsdp_config.json"
log() { echo "$(date '+%F %T') [capcp] $*"; }
have_all() { local f; for f in $FILES; do [ -s $1/$f ] || return 1; done; }
up() { local i; for i in 1 2 3 4 5; do ~/bin/gbk.sh $1 $2 keep 2>/dev/null | grep -q 'check=ok' && return 0; sleep 60; done; return 1; }
log "start on $(hostname -s) pid $$: $STAGE steps $STEPS, lag limit ${LAG} s"
for N in $STEPS; do
  A=$CK/global_step_$N/actor; C=$HOME/rl9beval_copy/${STAGE}_g$N/actor; M=$O/ckpt_cap$N.md5; S=$O/ckpt_cap$N.src
  if [ -s $M ] && [ -s $S ]; then log "step $N: trigger already written ($(cat $S))"; continue; fi
  mkdir -p $(dirname $C); SRC=""; TCK=""
  log "step $N: waiting for $STAGE to finish writing global_step_$N"
  while :; do
    L=$(cat $CK/latest_checkpointed_iteration.txt 2>/dev/null); L=${L//[^0-9]/}
    if [ -n "$L" ] && [ "$L" -ge "$N" ]; then
      if have_all $A; then
        TCK=$(stat -c %Y $A/model_world_size_4_rank_0.pt)
        if (cd $A && md5sum $FILES) > $M.tmp 2>/dev/null && [ "$(wc -l < $M.tmp)" -eq 6 ]; then
          rm -rf $C.tmp; mkdir -p $C.tmp
          if (cd $A && cp -p $FILES $C.tmp/) && (cd $C.tmp && md5sum -c --quiet $M.tmp); then
            rm -rf $C; mv $C.tmp $C
            log "step $N (written $(date -d @$TCK '+%T'), latest = $L): md5s of the originals taken, copy in $C checked"
            break
          fi
        fi
        log "step $N: md5/copy did not complete; retry"; sleep 20; continue
      fi
      if [ "$L" -gt "$N" ]; then
        if grep -qx "$N" $RK/ckpt_backed.list 2>/dev/null; then
          rclone md5sum $LOOPD/global_step_$N/actor --contimeout 30s --timeout 300s 2>/dev/null \
            | awk -v f=" $FILES " 'index(f, " " $2 " ") > 0' > $M.tmp
          [ "$(wc -l < $M.tmp)" -eq 6 ] && SRC=$LOOPD/global_step_$N/actor \
            && log "step $N: local files gone; md5s from the backup loop's Drive copy" && break
        fi
        log "step $N: local files gone before the copy and no usable Drive copy; skipped"; rm -f $M.tmp; continue 2
      fi
    fi
    sleep 60
  done
  if [ -z "$SRC" ]; then
    while :; do
      grep -qx "$N" $RK/ckpt_backed.list 2>/dev/null && { SRC=$LOOPD/global_step_$N/actor; log "step $N: in ckpt_backed.list $(( $(date +%s) - TCK )) s after the checkpoint"; break; }
      [ $(date +%s) -ge $((TCK + LAG)) ] && break
      sleep 60
    done
  fi
  if [ -z "$SRC" ]; then
    log "step $N: not backed up by the stage loop within $LAG s; uploading the copy"
    up $C $DREL/${STAGE}_g$N/actor || { log "step $N: ABORT: upload of $C failed"; continue; }
    SRC=gdrive:dopt_backup/$DREL/${STAGE}_g$N/actor
  fi
  echo "$SRC" > $S
  up $S $DREL/ckpt_cap$N.src || { log "step $N: ABORT: upload of ckpt_cap$N.src failed"; continue; }
  mv $M.tmp $M
  up $M $DREL/ckpt_cap$N.md5 || { log "step $N: ABORT: upload of ckpt_cap$N.md5 failed"; continue; }
  log "step $N: trigger on Drive (source $SRC; md5s $(tr '\n' ' ' < $M | cut -c1-120)...)"
done
log "done"
