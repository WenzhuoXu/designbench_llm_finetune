#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): 9B RL cap2 = capability stage 2, C3 sustained refinement in continuous parameters
# (T2) with rehearsal of stage 1's cells (coordinator 12-08 21:35; analysis/b27_eval_20261207/PLAN_capstage_20261208.md
# "Stage 2 (cap2) as fixed 12-08 21:35"). Continues cap1's update-20 adapter, optimizer state, scheduler, RNG, sampler /
# learner pool and per-cell scale for 24 more updates (global steps 21-44), one LoRA, KL 0, lr 1e-5, one optimizer step
# per update.
#   starts per update (128): T2 improve 96; maintenance T1 repair 8, T2 repair 2, T3 repair 4, T4 repair 6, T4 improve 12;
#     half fixed pool_r3h_9b prefixes / half learner per cell, same-cell fallback; T2 improve needs 5 remaining calls,
#     the other cells 2, in every draw path and for the destination cell at learner admission (dopt_rl/pool.py cap2)
#   rollout: 4 siblings; T2 improve 5 charged calls / at most 10 decisions, per-call reward x (.3 + .7 (41 - c) / 40),
#     c = ep.calls after the call, gamma 1; maintenance cap1's 2 calls / 3 decisions, reward, gamma .95, repair windows
#     end at the first feasible design (agent_loops_9b.yaml, harness_worker.py)
#   credit: first response only (estimator h), x2, scale-down by max(1, S_cell / S_ref), clip +-S_ref, centred validity;
#     every drawn cell's carried S replaced once by its own j = 0 range (adv.py AdvScale.reseed)
#   ppo_mini_batch_size 128 (512 rows, one step), bypass_mode true, cap1's sampling; total_training_steps 44
# Code = $R9/impl_cap2 (cap1 impl with adv.py / trainer.py from impl_r3h plus the cap2 additions, and pool.py /
# agent_loop.py / harness_worker.py / configs changed; CAP2.md lists every change); MD5SUMS checked.
# Run dir = $R9/cap2, seeded at the first start by $IMPL/scripts/build_cap2_seed.sh from cap1's global_step_20 (refused,
# exit 4, unless cap1/DONE exists and cap1's latest checkpoint is 20). cap1's files are only read.
# The stage script is impl_cap2's copy of scripts/b1_stage_9b.sh (md5 78b6d004, unchanged): CHAIN_DIR/USR1 -> rc 75
# (resumes from cap2's last checkpoint in the successor job), progress rule / $R9/cap2/STOP_REQUEST -> DONE + rc 0,
# refuses any path inside $W/dopt_b1 (rc 9), backs every checkpoint up to
# gdrive:dopt_backup/orchard/project/dopt_b1_9b/cap2 (impl_cap2's ckpt_backup_loop.sh: also the last one).
# Exit codes: those of b1_stage_9b.sh (0 finished, 5 pool / merged weights missing, 7 trainer failed, 9 a path inside
# dopt_b1, 75 time limit), 2 SWITCH.env missing, 4 impl_cap2 fails MD5SUMS / its config lacks the cap2 keys / the pool's
# sha1 is not f3c8d4d2 / cap1's step-20 checkpoint is absent / the seed check failed / the start weights differ from cap1's.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CONF=$R9/SWITCH.env
IMPL=$R9/impl_cap2
RUN=$R9/cap2
POOL=$R9/pool_r3h_9b
POOL_SHA1=f3c8d4d25a76eed74066c6a8e349ad714b34f95f
log() { echo "$(date '+%F %T') [61_cap2_9b] $*"; }
[ -s $CONF ] || { log "ABORT: $CONF missing (template dopt_sft/pending/SWITCH.env.template)"; exit 2; }
source $CONF
: "${MODEL:?SWITCH.env: MODEL unset}"
for p in "$IMPL" "$RUN" "$MODEL" "$POOL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
[ -s $MODEL/MERGE.json ] || { log "ABORT: merged start weights $MODEL/MERGE.json missing"; exit 5; }
[ -s $IMPL/scripts/b1_stage_9b.sh ] && [ -s $IMPL/scripts/build_cap2_seed.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or scripts/build_cap2_seed.sh, or fails its MD5SUMS"; exit 4; }
grep -q '^  dopt_cell_counts: {"T1|repair": 8, "T2|improve": 96, "T2|repair": 2, "T3|repair": 4, "T4|improve": 12, "T4|repair": 6}' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  dopt_cell_min_remaining: {"T2|improve": 5}' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  adv_version: h ' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  total_training_steps: 44 ' $IMPL/configs/b1_9b.yaml \
  && grep -q '^    ppo_mini_batch_size: 128 ' $IMPL/configs/b1_9b.yaml \
  && grep -q '^    use_kl_loss: false' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  cell_windows: {"T2|improve": \[5, 10\]}' $IMPL/configs/agent_loops_9b.yaml \
  || { log "ABORT: $IMPL configs lack the cap2 keys or have a KL term"; exit 4; }
if [ -s $POOL/pool.jsonl ]; then
  [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] || { log "ABORT: $POOL/pool.jsonl sha1 is not $POOL_SHA1"; exit 4; }
else
  rclone lsf gdrive:dopt_backup/trace/scratch/dopt/b1/pool_r3h_9b/pool.jsonl --contimeout 30s --timeout 120s >/dev/null 2>&1 \
    || { log "ABORT: pool_r3h_9b is neither in $POOL nor on Drive (trace/scratch/dopt/b1/pool_r3h_9b)"; exit 5; }
fi
# First start: build the run dir from cap1's global_step_20 (refused unless cap1 finished at step 20)
if [ ! -f $RUN/SEEDED_FROM.json ]; then
  [ -e $RUN ] && { log "ABORT: $RUN exists but is not seeded (no SEEDED_FROM.json); left as is"; exit 4; }
  log "seeding $RUN from cap1's global_step_20"
  bash $IMPL/scripts/build_cap2_seed.sh || { log "ABORT: seed refused or failed (cap1's step-20 checkpoint absent?)"; exit 4; }
fi
mkdir -p $RUN/logs
if [ ! -f $RUN/.seed_verified ]; then
  (cd $RUN && md5sum -c --quiet SEED.md5) > $RUN/logs/seed_check.log 2>&1 \
    || { log "ABORT: $RUN differs from its SEED.md5 ($RUN/logs/seed_check.log)"; exit 4; }
  touch $RUN/.seed_verified
  log "seed verified: $(wc -l < $RUN/SEED.md5) files = SEED.md5 ($(tr -d '\n' < $RUN/SEEDED_FROM.json | cut -c1-240))"
fi
# the adapter was trained on cap1's start weights: the merged model must be the same one (cap1's LOG.txt start line)
WANT=$(python3 -c "import json; print(json.load(open('$RUN/SEEDED_FROM.json')).get('cap1_start', ''))" 2>/dev/null | awk '{print $1}')
HAVE=$(basename $MODEL)
[ -z "$WANT" ] || [ "$WANT" = "$HAVE" ] || { log "ABORT: SWITCH.env MODEL $HAVE is not cap1's start weights $WANT"; exit 4; }
log "start: run $RUN, impl $IMPL, pool $POOL, DOPT_B1_9B_MODEL=$MODEL, resume from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo '?') (cap2 = global steps 21-44)"
export DOPT_B1_9B_MODEL=$MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL
export POOL_DREL=trace/scratch/dopt/b1/pool_r3h_9b POOL_WAIT_MIN=0
exec bash $IMPL/scripts/b1_stage_9b.sh
