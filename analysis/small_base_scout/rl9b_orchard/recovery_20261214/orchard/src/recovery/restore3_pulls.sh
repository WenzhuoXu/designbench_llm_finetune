#!/bin/bash
# Recovery 12-14: Drive pulls for stages 96-99 (t4d1c from step 17, rs1k). New names only; nothing a running stage reads.
# Run on the chain node: srun --overlap --jobid <chain job> -n1 -c4 bash restore3_pulls.sh
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; HS=$HOME/dopt_stack; D=gdrive:dopt_backup
RL=$HS/RECOVERY_LOG.txt
log() { echo "=== $(date '+%F %T') [pulls] $*" | tee -a $RL; }
RO="--contimeout 30s --timeout 600s --retries 5 --transfers 8 --checkers 8"
pull() {   # DRIVE_REL DEST: copy to DEST.tmp, check, mv (skipped when DEST exists)
  local rel=$1 dst=$2
  [ -e $dst ] && { log "$dst exists: skipped"; return 0; }
  rm -rf $dst.tmp; mkdir -p $dst.tmp
  rclone copy $D/$rel $dst.tmp $RO 2>> $HS/pulls.err && rclone check $D/$rel $dst.tmp --one-way $RO 2>> $HS/pulls.err \
    && mv $dst.tmp $dst && log "$rel -> $dst ($(find $dst -type f | wc -l) files, $(du -sb $dst | cut -f1) bytes, rclone check ok)" \
    || { log "FAILED: $rel -> $dst"; return 1; }
}
log "start on $(hostname -s)"
mkdir -p $R9/t4d1c/ckpt_gpg $R9/lab27/r5work
pull orchard/project/dopt_b1_9b/t4d1c/ckpt_gpg/global_step_17 $R9/t4d1c/ckpt_gpg/global_step_17
if [ ! -e $R9/t4d1c/progress.jsonl.drive ]; then
  rclone copyto $D/orchard/project/dopt_b1_9b/t4d1c/progress.jsonl $R9/t4d1c/progress.jsonl.drive.tmp $RO \
    && mv $R9/t4d1c/progress.jsonl.drive.tmp $R9/t4d1c/progress.jsonl.drive \
    && log "t4d1c progress.jsonl.drive: $(wc -l < $R9/t4d1c/progress.jsonl.drive) records, md5 $(md5sum < $R9/t4d1c/progress.jsonl.drive | cut -c1-32)"
fi
pull orchard/project/dopt_b1_9b/t4d1c_eval $R9/t4d1c_eval
pull orchard/home/lab27r5/pool $R9/lab27/r5work/pool
pull trace/scratch/dopt/b1/pool_r3h_9b $R9/pool_r3h_9b
if [ ! -s $R9/merged_run3.SHA1SUMS ]; then
  rclone copyto $D/trace/scratch/dopt/b1/merged_run3.SHA1SUMS $R9/merged_run3.SHA1SUMS.tmp $RO && mv $R9/merged_run3.SHA1SUMS.tmp $R9/merged_run3.SHA1SUMS
fi
pull trace/scratch/dopt/b1/merged_run3 $R9/merged_run3
if [ -s $R9/merged_run3/MERGE.json ]; then
  (cd $R9/merged_run3 && sha1sum -c --quiet $R9/merged_run3.SHA1SUMS) && log "merged_run3 passes merged_run3.SHA1SUMS ($(wc -l < $R9/merged_run3.SHA1SUMS) files; sha1 of the list $(sha1sum < $R9/merged_run3.SHA1SUMS | cut -c1-12)); MERGE.json: $(tr -d '\n' < $R9/merged_run3/MERGE.json | cut -c1-300)" \
    || log "FAILED: merged_run3 does not pass merged_run3.SHA1SUMS"
  E=$R9/rl9beval_orch/drc/rl9beval/expected/merged_run3.SHA1SUMS
  [ -s $E ] && { cmp -s $E $R9/merged_run3.SHA1SUMS && log "merged_run3.SHA1SUMS equals rl9beval's expected copy" || log "NOTE: merged_run3.SHA1SUMS differs from $E"; }
fi
log "end"
touch $HS/markers/pulls3
