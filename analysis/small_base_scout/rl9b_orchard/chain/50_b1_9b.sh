#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): the 9B B1 RL = dopt_b1_9b/impl/scripts/b1_stage_9b.sh (md5 78b6d004), which already
# carries the chain conventions of stages/40_b1.sh: CHAIN_DIR/USR1 -> rc 75 (resumes in the successor job from the last
# checkpoint), the progress rule / STOP_REQUEST -> DONE + rc 0, the checkpoint backup loop to
# gdrive:dopt_backup/orchard/project/dopt_b1_9b/run1 (never dopt_b1/run1).
# This wrapper only sets the start weights from /project/community/wxu2/dopt_b1_9b/SWITCH.env and makes a missing input
# fail at once instead of waiting: POOL_WAIT_MIN=0 (no 180-min wait for the pool on Drive) and the MERGE.json check.
# Installed by the coordinator from dopt_sft/pending once pool_v1_9b is on Drive (runbook step 3.3).
# Exit codes: those of b1_stage_9b.sh (0 finished, 5 pool / merged weights missing, 7 trainer failed, 75 time limit),
# 2 SWITCH.env missing.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CONF=$R9/SWITCH.env
log() { echo "$(date '+%F %T') [50_b1_9b] $*"; }
[ -s $CONF ] || { log "ABORT: $CONF missing (template dopt_sft/pending/SWITCH.env.template)"; exit 2; }
source $CONF
: "${MODEL:?SWITCH.env: MODEL unset}"
[ -s $MODEL/MERGE.json ] || { log "ABORT: merged start weights $MODEL/MERGE.json missing"; exit 5; }
rclone lsf gdrive:dopt_backup/trace/scratch/dopt/b1/pool_v1_9b/pool.jsonl --contimeout 30s --timeout 120s >/dev/null 2>&1 \
  || [ -s $R9/pool_v1_9b/pool.jsonl ] \
  || { log "ABORT: pool_v1_9b is neither on Drive (trace/scratch/dopt/b1/pool_v1_9b) nor in $R9/pool_v1_9b"; exit 5; }
log "start: DOPT_B1_9B_MODEL=$MODEL ($(python3 -c "import json; m=json.load(open('$MODEL/MERGE.json')); print(m.get('adapter'), m.get('adapter_sha1','')[:12])" 2>/dev/null))"
export DOPT_B1_9B_MODEL=$MODEL POOL_WAIT_MIN=0
exec bash $R9/impl/scripts/b1_stage_9b.sh
