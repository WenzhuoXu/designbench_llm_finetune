#!/bin/bash
# Coordinator 12-07 sync: run2's step-N held-out measurement (N = 60) on drc GPU 4 with exactly the step-24 pipeline
# (rl9beval/eval_rl9b.sh, unchanged: fetch + md5 check against the Orchard originals, merged_run3 check, convert, merge,
# vLLM, 40 held-out problems seed 0, table against cs3 seed 0, Drive backup). Waits for the md5 list that
# gmd5_orchard.sh puts on Drive (orchard/project/dopt_b1_9b/rl9beval_expected/ckpt_gN.md5), then runs the pipeline.
set -uo pipefail
N=${N:-60}
E=/home/wxu/dopt_9b/rl9beval
D=gdrive:dopt_backup/orchard/project/dopt_b1_9b/rl9beval_expected
mkdir -p $E/logs
log() { echo "$(date '+%F %T') [wait_g$N] $*" | tee -a $E/logs/wait_g$N.log; }
log "waiting for $D/ckpt_g$N.md5"
until [ -s $E/expected/ckpt_g$N.md5 ]; do
  rclone copy $D/ckpt_g$N.md5 $E/expected/ --contimeout 30s --timeout 120s > /dev/null 2>&1
  [ -s $E/expected/ckpt_g$N.md5 ] || sleep 300
done
log "expected md5 list present ($(wc -l < $E/expected/ckpt_g$N.md5) files); eval_rl9b.sh N=$N"
N=$N bash $E/eval_rl9b.sh
RC=$?
log "eval_rl9b.sh N=$N rc=$RC"
exit $RC
