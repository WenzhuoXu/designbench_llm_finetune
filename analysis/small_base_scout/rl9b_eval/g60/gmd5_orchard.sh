#!/bin/bash
#SBATCH -p preempt
#SBATCH --requeue
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 1-12:00:00
#SBATCH -J g60md5
#SBATCH -o /project/community/wxu2/dopt_b1_9b/rl9beval_expected/g60md5_%j.out
# Coordinator 12-07 sync: run2's step-60 held-out measurement on drc uses the step-24 pipeline (rl9beval/eval_rl9b.sh),
# whose first step checks the Drive download against md5s of the Orchard originals. This job waits until run2's backup
# loop has put global_step_N on Drive (run2/ckpt_backed.list; gbk.sh check=ok against the local files), takes the md5s of
# the actor files the pipeline fetches (as ckpt_g24.md5: 4 model shards, lora_train_meta.json, fsdp_config.json) and puts
# ckpt_gN.md5 on Drive (orchard/project/dopt_b1_9b/rl9beval_expected/, gbk.sh, md5-checked) for the drc waiter.
# veRL keeps the last two checkpoints on disk; if the local step-N shards are already gone, the md5s are read from the
# Drive copy that the backup loop checked against them (rclone md5sum). Reads run2 only; writes only rl9beval_expected.
# Exit codes: 0 done, 3 md5 failed, 4 Drive upload failed.
set -uo pipefail
N=${N:-60}
R=/project/community/wxu2/dopt_b1_9b/run2
O=/project/community/wxu2/dopt_b1_9b/rl9beval_expected
DREL=orchard/project/dopt_b1_9b/rl9beval_expected
CKD=gdrive:dopt_backup/orchard/project/dopt_b1_9b/run2/ckpt_gpg/global_step_$N/actor
FILES="model_world_size_4_rank_0.pt model_world_size_4_rank_1.pt model_world_size_4_rank_2.pt model_world_size_4_rank_3.pt lora_train_meta.json fsdp_config.json"
log() { echo "$(date '+%F %T') [g${N}md5] $*"; }
mkdir -p $O
if [ ! -s $O/ckpt_g$N.md5 ]; then
  log "waiting for step $N in $R/ckpt_backed.list"
  until grep -qx "$N" $R/ckpt_backed.list 2>/dev/null; do sleep 300; done
  A=$R/ckpt_gpg/global_step_$N/actor
  if (cd $A 2>/dev/null && md5sum $FILES) > $O/ckpt_g$N.md5.tmp 2>/dev/null; then
    log "md5s from the Orchard originals in $A"
  else
    rclone md5sum $CKD --contimeout 30s --timeout 300s 2>/dev/null \
      | awk -v f=" $FILES " 'index(f, " " $2 " ") > 0' > $O/ckpt_g$N.md5.tmp
    log "local step-$N shards gone: md5s from the Drive copy (backup loop check=ok against the originals)"
  fi
  [ "$(wc -l < $O/ckpt_g$N.md5.tmp)" -eq 6 ] && mv $O/ckpt_g$N.md5.tmp $O/ckpt_g$N.md5 \
    || { log "ABORT: md5 list of step $N incomplete ($(wc -l < $O/ckpt_g$N.md5.tmp) of 6)"; exit 3; }
fi
log "ckpt_g$N.md5: $(tr '\n' ' ' < $O/ckpt_g$N.md5)"
for i in 1 2 3 4 5; do
  ~/bin/gbk.sh $O/ckpt_g$N.md5 $DREL/ckpt_g$N.md5 keep | grep -q 'check=ok' && { log "on Drive: $DREL/ckpt_g$N.md5"; exit 0; }
  sleep 60
done
log "ABORT: Drive upload of ckpt_g$N.md5 failed"; exit 4
