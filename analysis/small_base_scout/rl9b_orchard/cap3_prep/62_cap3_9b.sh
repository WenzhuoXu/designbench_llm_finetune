#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): 9B RL cap3 = capability stage 3, redesign starts (coordinator 12-09 08:20;
# analysis/b27_eval_20261207/PLAN_capstage_20261208.md "Stage 3 (cap3) as fixed 12-09 08:15", roundtable
# 20261209-074459-bbdd). Continues cap2's update-44 adapter, optimizer state, scheduler, RNG, sampler / learner pool and
# per-cell scale for 24 more updates (global steps 45-68), one LoRA, KL 0, lr 1e-5, one optimizer step per update.
#   starts per update (128): T4 improve 56 (28 from boards whose design0 carries 20 sheets, 28 from bare boards after
#     feasibility; half fixed pool_r3h_9b / half learner, same-cell fallback, an unfilled half falls to the other half;
#     >= 5 remaining calls); T3 reverted-anchor 40 from the bank $BANK (steps 45-52 rho .10-.25, 53-60 .25-.50, 61-68 32 x
#     .50-1.0 + 8 native design0; problems rotate before a start is reused); maintenance T2 improve 16, T1 repair 6,
#     T3 repair 4, T4 repair 4, T2 repair 2 (cap2's rules); T1 improve 0 (dopt_rl/pool.py cap3 block)
#   rollout: 4 siblings; T4 improve, T3 anchor, T2 improve 5 charged calls / at most 10 decisions, per-call reward x
#     (.3 + .7 (41 - c) / 40), gamma 1; T4 improve reward ln[(C_before + .01) / (C_after + .01)], T2 / T3 incumbent gain / s_P;
#     repair cells cap1's 2 calls / 3 decisions, violation reward, gamma .95, end at the first feasible design
#   credit: first response only (estimator h), x2, scale-down by max(1, S_cell / S_ref), clip +-S_ref, centred validity;
#     T4|improve and T3|anchor re-seed their S once from their own j = 0 ranges (12-row minimum)
#   ppo_mini_batch_size 128 (512 rows, one step), bypass_mode true, cap2's sampling; total_training_steps 68
# Code = $R9/impl_cap3 (impl_cap2 with reward.py, harness_worker.py, pool.py, configs and the seed script changed;
# CAP3.md lists every change); MD5SUMS checked. Anchor bank = $R9/cap3_prep/bank3 = bank2's lines verbatim (old-rule
# resets, reset_rule "revert"; cap3_resize.py's re-sized resets, "resize"; 12 native design0 starts, "native") plus
# cap3_path.py's retained-best designs of the re-run stage-i paths, reset_rule "path" (coordinator 12-09: 3 paths per
# problem, <= 8 per problem and band spread over rho, bands by rho (0,.25] / (.25,.5] / > .5; build_anchor_bank.py
# --only-path, assembled by run_path.sh), sha1 pinned below.
# Run dir = $R9/cap3, seeded at the first start by $IMPL/scripts/build_cap3_seed.sh from cap2's global_step_44 (refused,
# exit 4, unless cap2/DONE exists and cap2's latest checkpoint is 44). cap2's files are only read.
# The stage script is impl_cap3's copy of scripts/b1_stage_9b.sh (md5 78b6d004, unchanged): CHAIN_DIR/USR1 -> rc 75
# (resumes from cap3's last checkpoint in the successor job), progress rule / $R9/cap3/STOP_REQUEST -> DONE + rc 0,
# refuses any path inside $W/dopt_b1 (rc 9), backs every checkpoint up to
# gdrive:dopt_backup/orchard/project/dopt_b1_9b/cap3 (ckpt_backup_loop.sh: also the last one).
# Exit codes: those of b1_stage_9b.sh (0 finished, 5 pool / merged weights missing, 7 trainer failed, 9 a path inside
# dopt_b1, 75 time limit), 2 SWITCH.env missing, 4 impl_cap3 fails MD5SUMS / its config lacks the cap3 keys / the pool's
# or the bank's sha1 differs / cap2 has not finished at step 44 / the seed check failed / the start weights differ from cap1's.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CONF=$R9/SWITCH.env
IMPL=$R9/impl_cap3
RUN=$R9/cap3
POOL=$R9/pool_r3h_9b
POOL_SHA1=f3c8d4d25a76eed74066c6a8e349ad714b34f95f
BANK=$R9/cap3_prep/bank3/anchor_bank.jsonl
BANK_SHA1=535820ea5ff02b01c89d5a57a8a6d4c197ffbd13
log() { echo "$(date '+%F %T') [62_cap3_9b] $*"; }
[ -s $CONF ] || { log "ABORT: $CONF missing (template dopt_sft/pending/SWITCH.env.template)"; exit 2; }
source $CONF
: "${MODEL:?SWITCH.env: MODEL unset}"
for p in "$IMPL" "$RUN" "$MODEL" "$POOL" "$BANK"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
[ -s $MODEL/MERGE.json ] || { log "ABORT: merged start weights $MODEL/MERGE.json missing"; exit 5; }
[ -s $IMPL/scripts/b1_stage_9b.sh ] && [ -s $IMPL/scripts/build_cap3_seed.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or scripts/build_cap3_seed.sh, or fails its MD5SUMS"; exit 4; }
grep -q '^  dopt_cell_counts: {"T1|repair": 6, "T2|improve": 16, "T2|repair": 2, "T3|anchor": 40, "T3|repair": 4, "T4|improve#bare": 28, "T4|improve#sheets": 28, "T4|repair": 4}' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  dopt_cell_min_remaining: {"T2|improve": 5, "T4|improve": 5}' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  dopt_anchor_bank: ${oc.env:DOPT_B1_ANCHOR_BANK,""}' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  adv_version: h ' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  adv_reseed_cells: \["T4|improve", "T3|anchor"\]' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  total_training_steps: 68 ' $IMPL/configs/b1_9b.yaml \
  && grep -q '^    ppo_mini_batch_size: 128 ' $IMPL/configs/b1_9b.yaml \
  && grep -q '^    use_kl_loss: false' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  cell_windows: {"T2|improve": \[5, 10\], "T3|anchor": \[5, 10\], "T4|improve": \[5, 10\]}' $IMPL/configs/agent_loops_9b.yaml \
  && grep -q '^UTILITY = {"T4|improve": "log"}' $IMPL/dopt_rl/reward.py \
  || { log "ABORT: $IMPL configs lack the cap3 keys or have a KL term"; exit 4; }
if [ -s $POOL/pool.jsonl ]; then
  [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] || { log "ABORT: $POOL/pool.jsonl sha1 is not $POOL_SHA1"; exit 4; }
else
  rclone lsf gdrive:dopt_backup/trace/scratch/dopt/b1/pool_r3h_9b/pool.jsonl --contimeout 30s --timeout 120s >/dev/null 2>&1 \
    || { log "ABORT: pool_r3h_9b is neither in $POOL nor on Drive (trace/scratch/dopt/b1/pool_r3h_9b)"; exit 5; }
fi
[ -s $BANK ] && [ "$(sha1sum < $BANK | cut -c1-40)" = "$BANK_SHA1" ] \
  || { log "ABORT: anchor bank $BANK missing or its sha1 is not $BANK_SHA1"; exit 4; }
# First start: build the run dir from cap2's global_step_44 (refused unless cap2 finished at step 44)
if [ ! -f $RUN/SEEDED_FROM.json ]; then
  [ -e $RUN ] && { log "ABORT: $RUN exists but is not seeded (no SEEDED_FROM.json); left as is"; exit 4; }
  [ -f $R9/cap2/DONE ] || { log "ABORT: cap2 has not finished ($R9/cap2/DONE missing); cap3 does not start"; exit 4; }
  [ "$(cat $R9/cap2/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)" = 44 ] && [ -d $R9/cap2/ckpt_gpg/global_step_44 ] \
    || { log "ABORT: cap2's latest checkpoint is not global_step_44; cap3 does not start"; exit 4; }
  log "seeding $RUN from cap2's global_step_44"
  bash $IMPL/scripts/build_cap3_seed.sh || { log "ABORT: seed refused or failed"; exit 4; }
fi
mkdir -p $RUN/logs
if [ ! -f $RUN/.seed_verified ]; then
  (cd $RUN && md5sum -c --quiet SEED.md5) > $RUN/logs/seed_check.log 2>&1 \
    || { log "ABORT: $RUN differs from its SEED.md5 ($RUN/logs/seed_check.log)"; exit 4; }
  touch $RUN/.seed_verified
  log "seed verified: $(wc -l < $RUN/SEED.md5) files = SEED.md5 ($(tr -d '\n' < $RUN/SEEDED_FROM.json | cut -c1-240))"
fi
# the adapter was trained on cap1's start weights: the merged model must be the same one
WANT=$(python3 -c "import json; print(json.load(open('$RUN/SEEDED_FROM.json')).get('cap1_start', ''))" 2>/dev/null | awk '{print $1}')
HAVE=$(basename $MODEL)
[ -z "$WANT" ] || [ "$WANT" = "$HAVE" ] || { log "ABORT: SWITCH.env MODEL $HAVE is not cap1's start weights $WANT"; exit 4; }
log "start: run $RUN, impl $IMPL, pool $POOL, bank $BANK, DOPT_B1_9B_MODEL=$MODEL, resume from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo '?') (cap3 = global steps 45-68)"
export DOPT_B1_9B_MODEL=$MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL DOPT_B1_ANCHOR_BANK=$BANK
export POOL_DREL=trace/scratch/dopt/b1/pool_r3h_9b POOL_WAIT_MIN=0
exec bash $IMPL/scripts/b1_stage_9b.sh
