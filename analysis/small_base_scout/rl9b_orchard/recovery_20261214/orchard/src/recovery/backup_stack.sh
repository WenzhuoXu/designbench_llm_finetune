#!/bin/bash
# Recovery 12-14: one tar of the small rebuilt pieces of the stack (everything that is not already a Drive folder of its
# own), kept in $HOME/dopt_stack/backup and pushed to gdrive:dopt_backup/recovery_20261214/. Reads only.
#   backup_stack.sh [TAG]      run on the chain node: srun --overlap --jobid <chain job> -n1 -c4 bash backup_stack.sh
set -uo pipefail
W=/project/community/wxu2; HS=$HOME/dopt_stack; RL=$HS/RECOVERY_LOG.txt; TAG=${1:-$(date +%Y%m%d_%H%M)}
log() { echo "=== $(date '+%F %T') [backup] $*" | tee -a $RL; }
mkdir -p $HS/backup
T=$HS/backup/stack_small_$TAG.tar
cd $W
LIST="dopt_b1_9b/rs1_prep dopt_b1_9b/t4d1_prep dopt_b1_9b/impl dopt_b1_9b/impl_rs1 dopt_b1_9b/impl_rs1k dopt_b1_9b/impl_t4d1
dopt_b1_9b/harness dopt_b1_9b/harness_rs1 dopt_b1_9b/pool_rs1 dopt_b1_9b/pool_t4d1 dopt_b1_9b/rs1
dopt_b1_9b/t4d1c/QUOTAS.json dopt_b1_9b/t4d1c/adv_scale.json dopt_b1_9b/t4d1c/trigger.json dopt_b1_9b/t4d1c/progress.jsonl
dopt_b1_9b/t4d1c/progress.jsonl.drive dopt_b1_9b/t4d1c/DONE dopt_b1_9b/t4d1c/ckpt_gpg/latest_checkpointed_iteration.txt
dopt_b1_9b/lab27/step7 dopt_b1_9b/lab27/step6/measure_orch_lab27s6.sh dopt_b1_9b/lab27/step6/measure_orch_lab27s6.sh.md5
dopt_b1_9b/lab27/t1c/up dopt_b1_9b/lab27/t1c/data dopt_b1_9b/lab27/t1c/harness_t1c dopt_b1_9b/lab27/t1c/MD5SUMS_stack
dopt/solvers/env_pinned.sh dopt/solvers/bin/python_pinned dopt/data/families/v4/T3 merged_run3.SHA1SUMS"
E=""; for p in $LIST; do [ -e $p ] && E="$E $p"; done
[ -e dopt_b1_9b/merged_run3.SHA1SUMS ] && E="$E dopt_b1_9b/merged_run3.SHA1SUMS"
tar -cf $T.tmp --exclude='dopt_b1_9b/lab27/step7/work' --exclude='__pycache__' $E 2> $HS/backup/tar_$TAG.err \
  && tar -rf $T.tmp -C $HOME --exclude='dopt_stack/backup' --exclude='dopt_stack/tar_code_dir' dopt_stack bin/gbk.sh 2>> $HS/backup/tar_$TAG.err \
  && mv $T.tmp $T || { log "FAILED: tar ($(tail -1 $HS/backup/tar_$TAG.err))"; exit 2; }
tar -tf $T | wc -l > $T.count
log "$T: $(stat -c %s $T) bytes, $(cat $T.count) entries, md5 $(md5sum < $T | cut -c1-32)"
~/bin/gbk.sh $T recovery_20261214/$(basename $T) keep >> $HS/backup/gbk.log 2>&1 && log "on Drive: recovery_20261214/$(basename $T) ($(tail -1 $HS/backup/gbk.log | cut -c1-160))" || log "FAILED: Drive push of $T"
