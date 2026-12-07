#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): 9B RL r3 (coordinator 12-07 15:35, after the r3 review) = restart from update 0 on
# merged_run3 (SWITCH.env MODEL; fresh LoRA, optimizer and sampler) with these changes against run2:
#   1. branch decisions only (estimator c4, dopt_rl/adv.py): rows at j >= 1 get A = 0 (validity included) and the |A|
#      filter drops them; the j = 0 return is the two-call reward-to-go; per-cell ranges from j = 0 rows;
#      ppo_mini_batch_size 128 (x n 4 = 512 rows = the most j = 0 rows): one optimizer step per update, lr 1e-5,
#      betas [.9, .95]; bypass_mode true; calculate_entropy true (trainer-side entropy from the update forward)
#   2. small-range cells up-weighted after the clip, multiplier min(3, S_ref / max(S_cell, 0.05)); large cells shrunk
#      as in c; the first update's S = its own j = 0 ranges (adv_scale.json written here with S empty, gain 1.0)
#   3. reward and repair continuation: run2's, unchanged
#   4. pool_r3_9b = pool_v1_9b (entries byte-identical) + the initial states of 493 already generated, unused,
#      eligible v4 train problems; family_units.json and every s_P are pool_v1_9b's
# Code = $R9/impl_r3: a copy of impl_r2 with dopt_rl/{adv,trainer}.py and configs/b1_9b.yaml replaced and
# configs/adv_scale_seed_9b_r3.json (S empty) added (MD5SUMS in the dir). The stage script is impl_r3's copy of
# scripts/b1_stage_9b.sh (md5 78b6d004, unchanged): CHAIN_DIR/USR1 -> rc 75 (resumes from the last checkpoint),
# progress rule / $R9/run3/STOP_REQUEST -> DONE + rc 0, refuses any path inside $W/dopt_b1 (rc 9), backs every
# checkpoint up to gdrive:dopt_backup/orchard/project/dopt_b1_9b/run3.
# Pool: $R9/pool_r3_9b, else fetched by b1_stage_9b.sh from gdrive:dopt_backup/trace/scratch/dopt/b1/pool_r3_9b.
# Exit codes: those of b1_stage_9b.sh (0 finished, 5 pool / merged weights / impl_r3 missing, 7 trainer failed,
# 9 a path inside dopt_b1, 75 time limit), 2 SWITCH.env missing.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CONF=$R9/SWITCH.env
IMPL=$R9/impl_r3
RUN=$R9/run3
POOL=$R9/pool_r3_9b
DREL=trace/scratch/dopt/b1/pool_r3_9b
SEED=$IMPL/configs/adv_scale_seed_9b_r3.json
log() { echo "$(date '+%F %T') [53_b1_9b_r3] $*"; }
[ -s $CONF ] || { log "ABORT: $CONF missing (template dopt_sft/pending/SWITCH.env.template)"; exit 2; }
source $CONF
: "${MODEL:?SWITCH.env: MODEL unset}"
for p in "$IMPL" "$RUN" "$POOL" "$MODEL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
[ -s $MODEL/MERGE.json ] || { log "ABORT: merged start weights $MODEL/MERGE.json missing"; exit 5; }
[ -s $IMPL/configs/b1_9b.yaml ] && [ -s $SEED ] && [ -s $IMPL/scripts/b1_stage_9b.sh ] \
  && grep -q '^  adv_version: c4' $IMPL/configs/b1_9b.yaml \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh, $SEED or a configs/b1_9b.yaml with adv_version c4"; exit 5; }
rclone lsf gdrive:dopt_backup/$DREL/pool.jsonl --contimeout 30s --timeout 120s >/dev/null 2>&1 \
  || [ -s $POOL/pool.jsonl ] \
  || { log "ABORT: pool_r3_9b is neither on Drive ($DREL) nor in $POOL"; exit 5; }
mkdir -p $RUN
# First start only (no adv_scale.json, no checkpoint): S empty, gain 1.0, steps [], so the trainer divides update 1 by
# its own j = 0 ranges and stores them as S (trainer.py _group_stats). b1_stage_9b.sh seeds only when adv_scale.json is
# absent, so its 27B seed is not used; a resumed run3 keeps its own EMA state.
if [ ! -f $RUN/adv_scale.json ] && [ ! -f $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ]; then
  cp $SEED $RUN/adv_scale.json.tmp && mv $RUN/adv_scale.json.tmp $RUN/adv_scale.json \
    || { log "ABORT: could not write $RUN/adv_scale.json"; exit 5; }
  log "adv_scale.json written from $SEED (S empty: update 1 uses its own ranges; gain 1.0)"
fi
log "start: run $RUN, impl $IMPL, pool $POOL, DOPT_B1_9B_MODEL=$MODEL ($(python3 -c "import json; m=json.load(open('$MODEL/MERGE.json')); print(m.get('adapter'), m.get('adapter_sha1','')[:12])" 2>/dev/null))"
export DOPT_B1_9B_MODEL=$MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL POOL_DREL=$DREL POOL_WAIT_MIN=0
exec bash $IMPL/scripts/b1_stage_9b.sh
