#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): 9B RL run2 (coordinator 12-06 20:35) = restart from update 0 with a smaller
# step: ONE optimizer step per update (ppo_mini_batch_size 384 x n 4 = 1,536 rows >= any update's rows), lr 1e-5,
# adv_scale seeded from run1 update 1's own ranges with gain 1.0. Same start weights (SWITCH.env MODEL = merged_run3),
# same pool_v1_9b, fresh LoRA / optimizer / sampler; run1 stays as the record.
# Code = $R9/impl_r2: a copy of impl (trainer.py 326a2421 etc.) whose configs/b1_9b.yaml is the run2 config
# (local overlay/configs/b1_9b_r2.yaml) plus configs/adv_scale_seed_9b_u1.json. The stage script is impl_r2's copy of
# scripts/b1_stage_9b.sh (md5 78b6d004, unchanged): CHAIN_DIR/USR1 -> rc 75 (resumes from the last checkpoint),
# progress rule / $R9/run2/STOP_REQUEST -> DONE + rc 0, refuses any path inside $W/dopt_b1 (rc 9), and backs every
# checkpoint up to gdrive:dopt_backup/orchard/project/dopt_b1_9b/run2 (DRIVE_RUN = basename of the run dir).
# Exit codes: those of b1_stage_9b.sh (0 finished, 5 pool / merged weights / impl_r2 missing, 7 trainer failed,
# 9 a path inside dopt_b1, 75 time limit), 2 SWITCH.env missing.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CONF=$R9/SWITCH.env
IMPL=$R9/impl_r2
RUN=$R9/run2
log() { echo "$(date '+%F %T') [51_b1_9b_r2] $*"; }
[ -s $CONF ] || { log "ABORT: $CONF missing (template dopt_sft/pending/SWITCH.env.template)"; exit 2; }
source $CONF
: "${MODEL:?SWITCH.env: MODEL unset}"
for p in "$IMPL" "$RUN" "$MODEL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
[ -s $MODEL/MERGE.json ] || { log "ABORT: merged start weights $MODEL/MERGE.json missing"; exit 5; }
[ -s $IMPL/configs/b1_9b.yaml ] && [ -s $IMPL/configs/adv_scale_seed_9b_u1.json ] && [ -s $IMPL/scripts/b1_stage_9b.sh ] \
  || { log "ABORT: $IMPL lacks configs/b1_9b.yaml, configs/adv_scale_seed_9b_u1.json or scripts/b1_stage_9b.sh"; exit 5; }
rclone lsf gdrive:dopt_backup/trace/scratch/dopt/b1/pool_v1_9b/pool.jsonl --contimeout 30s --timeout 120s >/dev/null 2>&1 \
  || [ -s $R9/pool_v1_9b/pool.jsonl ] \
  || { log "ABORT: pool_v1_9b is neither on Drive (trace/scratch/dopt/b1/pool_v1_9b) nor in $R9/pool_v1_9b"; exit 5; }
mkdir -p $RUN
# First start only (no adv_scale.json, no checkpoint): S = run1 update 1's own per-cell ranges, gain 1.0, steps [].
# b1_stage_9b.sh seeds only when adv_scale.json is absent, so its 27B seed (gain 2.1) is not used; a resumed run2
# keeps its own EMA state.
if [ ! -f $RUN/adv_scale.json ] && [ ! -f $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ]; then
  cp $IMPL/configs/adv_scale_seed_9b_u1.json $RUN/adv_scale.json.tmp && mv $RUN/adv_scale.json.tmp $RUN/adv_scale.json \
    || { log "ABORT: could not seed $RUN/adv_scale.json"; exit 5; }
  log "adv_scale.json seeded from $IMPL/configs/adv_scale_seed_9b_u1.json (run1 update 1 ranges, gain 1.0)"
fi
log "start: run $RUN, impl $IMPL, DOPT_B1_9B_MODEL=$MODEL ($(python3 -c "import json; m=json.load(open('$MODEL/MERGE.json')); print(m.get('adapter'), m.get('adapter_sha1','')[:12])" 2>/dev/null))"
export DOPT_B1_9B_MODEL=$MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN POOL_WAIT_MIN=0
exec bash $IMPL/scripts/b1_stage_9b.sh
