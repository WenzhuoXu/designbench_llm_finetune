#!/bin/bash
# Chain stage, recovery wave 2 (12-14 15:35 sweep took envs/, hf/, repo_verl/ ...): holds the chain job while the envs
# (~/envkit/restore_envs.sh, Drive env_backup/20261203) and the Qwen3.5-9B base (HF hub) are put back by srun --overlap
# steps of this job. Ends rc 0 when ~/dopt_stack/markers/w2_ready exists (written after the checks passed and the
# .failed markers of 94-99 were moved to logs/); the chain then runs 94 (resume from the newest complete checkpoint).
# No GPU use. Exit codes: 0 ready; 4 not ready after 150 min.
M=/home/wxu2/dopt_stack/markers/w2_ready
log() { echo "=== $(date '+%F %T') [93s_wait_restore_w2_9b] $*"; }
log "waiting for $M"
for i in $(seq 1 600); do
  [ -e $M ] && { log "ready: $(cat $M 2>/dev/null | head -1)"; exit 0; }
  sleep 15
done
log "ABORT: $M missing after 150 min"; exit 4
