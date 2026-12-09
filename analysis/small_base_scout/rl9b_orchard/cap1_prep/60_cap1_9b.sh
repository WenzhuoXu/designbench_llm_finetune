#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): 9B RL cap1 = capability stage 1, executable actions + reaching feasibility
# (coordinator 12-08 20:15, final recipe 20:35; analysis/b27_eval_20261207/PLAN_capstage_20261208.md). run2's recipe
# (stage 51) with the start-state draw per update changed: T4 68 starts (run2's T4 phase mix, a 34-slot cycle twice),
# T1 34 / T3 18 / T2 8 infeasible-incumbent (repair) starts only; no T1-T3 improve starts, none admitted as learner
# states; fixed strata under 20 entries not drawn. Pool pool_r3h_9b (sha1 f3c8d4d2), learner states as run2 (mix1).
# Also: bypass_mode true (no old-log-prob recompute; loss unchanged), hard cap 20 updates (total_training_steps).
# Unchanged from run2: start weights merged_run3 (SWITCH.env MODEL) + fresh LoRA r64 / alpha 128, lr 1e-5, one optimizer
# step per update, estimator c with the eight-cell seed adv_scale_seed_9b_u1.json (S_ref keeps run2's reference when the
# T1-T3 improve cells are absent: their S stays at the seed), gamma .95, dopt_gpg, KL 0, k_calls 2, repair windows end at
# the first feasible design, checkpoint every update (save_freq 1, every checkpoint backed up to Drive), progress rule.
# Code = $R9/impl_cap1: impl_r2 with configs/b1_9b.yaml (local cap1_prep/b1_9b_cap1.yaml) and dopt_rl/pool.py (local
# cap1_prep/pool.py) replaced; MD5SUMS checked. The stage script is impl_cap1's copy of scripts/b1_stage_9b.sh (md5
# 78b6d004, unchanged): CHAIN_DIR/USR1 -> rc 75 (resumes from the last checkpoint), progress rule / $R9/cap1/STOP_REQUEST
# -> DONE + rc 0, refuses any path inside $W/dopt_b1 (rc 9), backs every checkpoint up to
# gdrive:dopt_backup/orchard/project/dopt_b1_9b/cap1.
# Exit codes: those of b1_stage_9b.sh (0 finished, 5 pool / merged weights / impl_cap1 missing, 7 trainer failed,
# 9 a path inside dopt_b1, 75 time limit), 2 SWITCH.env missing, 4 impl_cap1 fails MD5SUMS / its config lacks the cap1
# keys, or the pool's sha1 is not f3c8d4d2.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CONF=$R9/SWITCH.env
IMPL=$R9/impl_cap1
RUN=$R9/cap1
POOL=$R9/pool_r3h_9b
POOL_SHA1=f3c8d4d25a76eed74066c6a8e349ad714b34f95f
log() { echo "$(date '+%F %T') [60_cap1_9b] $*"; }
[ -s $CONF ] || { log "ABORT: $CONF missing (template dopt_sft/pending/SWITCH.env.template)"; exit 2; }
source $CONF
: "${MODEL:?SWITCH.env: MODEL unset}"
for p in "$IMPL" "$RUN" "$MODEL" "$POOL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
[ -s $MODEL/MERGE.json ] || { log "ABORT: merged start weights $MODEL/MERGE.json missing"; exit 5; }
[ -s $IMPL/scripts/b1_stage_9b.sh ] && [ -s $IMPL/configs/adv_scale_seed_9b_u1.json ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or configs/adv_scale_seed_9b_u1.json, or fails its MD5SUMS"; exit 4; }
grep -q '^  dopt_fam_counts: {T1: 34, T2: 8, T3: 18, T4: 68}' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  dopt_fam_phase: {T1: repair, T2: repair, T3: repair}' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  dopt_fix_min_entries: 20' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  total_training_steps: 20 ' $IMPL/configs/b1_9b.yaml \
  && grep -q '^    use_kl_loss: false' $IMPL/configs/b1_9b.yaml \
  || { log "ABORT: $IMPL/configs/b1_9b.yaml lacks the cap1 draw keys or has a KL term"; exit 4; }
if [ -s $POOL/pool.jsonl ]; then
  [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] || { log "ABORT: $POOL/pool.jsonl sha1 is not $POOL_SHA1"; exit 4; }
else
  rclone lsf gdrive:dopt_backup/trace/scratch/dopt/b1/pool_r3h_9b/pool.jsonl --contimeout 30s --timeout 120s >/dev/null 2>&1 \
    || { log "ABORT: pool_r3h_9b is neither in $POOL nor on Drive (trace/scratch/dopt/b1/pool_r3h_9b)"; exit 5; }
fi
mkdir -p $RUN
# First start only (no adv_scale.json, no checkpoint): S = run1 update 1's own eight-cell ranges, gain 1.0, steps [], as
# run2. b1_stage_9b.sh seeds only when adv_scale.json is absent, so its 27B seed is not used; a resumed cap1 keeps its own
# EMA state (absent cells keep their seeded S).
if [ ! -f $RUN/adv_scale.json ] && [ ! -f $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ]; then
  cp $IMPL/configs/adv_scale_seed_9b_u1.json $RUN/adv_scale.json.tmp && mv $RUN/adv_scale.json.tmp $RUN/adv_scale.json \
    || { log "ABORT: could not seed $RUN/adv_scale.json"; exit 5; }
  log "adv_scale.json seeded from $IMPL/configs/adv_scale_seed_9b_u1.json (run1 update 1 ranges, eight cells, gain 1.0)"
fi
log "start: run $RUN, impl $IMPL, pool $POOL, DOPT_B1_9B_MODEL=$MODEL ($(python3 -c "import json; m=json.load(open('$MODEL/MERGE.json')); print(m.get('adapter'), m.get('adapter_sha1','')[:12])" 2>/dev/null)), resume from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)"
export DOPT_B1_9B_MODEL=$MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL
export POOL_DREL=trace/scratch/dopt/b1/pool_r3h_9b POOL_WAIT_MIN=0
exec bash $IMPL/scripts/b1_stage_9b.sh
