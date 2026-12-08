#!/bin/bash
# run2 step-N held-out measurement, drc side, v2 (coordinator 20:04 12-07). Waits for ckpt_gN.md5 on Drive (put there
# last by Orchard's gcopy_orchard.sh, after its own copy of the step-N actor files is on Drive), fetches that copy
# (rl9beval_expected/gN/actor) into the pipeline's checkpoint dir, then runs eval_rl9b.sh unchanged. eval_rl9b.sh checks
# the files against the md5s of the Orchard originals and fetches from run2's backup only if they differ.
set -uo pipefail
N=${N:-60}; E=/home/wxu/dopt_9b/rl9beval; A=$E/ckpt/global_step_$N/actor
D=gdrive:dopt_backup/orchard/project/dopt_b1_9b/rl9beval_expected
mkdir -p $E/logs $E/expected
log() { echo "$(date '+%F %T') [wait_g$N v2] $*" >> $E/logs/wait_g$N.log; }
log "waiting for $D/ckpt_g$N.md5"
until [ -s $E/expected/ckpt_g$N.md5 ]; do
  rclone copy $D/ckpt_g$N.md5 $E/expected/ --contimeout 30s --timeout 120s > /dev/null 2>&1
  [ -s $E/expected/ckpt_g$N.md5 ] || sleep 300
done
log "ckpt_g$N.md5 on drc"
if rclone lsf $D/g$N/actor --contimeout 30s --timeout 120s 2>/dev/null | grep -q model_world_size_4_rank_0.pt; then
  rclone copy $D/g$N/actor $A \
    --include 'model_world_size_4_rank_*.pt' --include 'lora_train_meta.json' --include 'fsdp_config.json' \
    --contimeout 30s --timeout 600s --retries 5 >> $E/logs/ckpt_$N.log 2>&1
  log "fetched $D/g$N/actor (rclone rc=$?)"
fi
log "starting eval_rl9b.sh N=$N"
N=$N bash $E/eval_rl9b.sh
log "eval_rl9b.sh ended rc=$?"
