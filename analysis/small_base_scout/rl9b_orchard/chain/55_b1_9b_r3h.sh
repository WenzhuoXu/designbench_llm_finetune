#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): 9B RL r3h (coordinator 12-07 16:50; replaces the two-call r3 of
# pending/53_b1_9b_r3.sh, which is not to be installed: both use run dir run3) = restart from update 0 on merged_run3
# (SWITCH.env MODEL; fresh LoRA r64 / alpha 128, fresh optimizer and sampler) with these changes against run2:
#   A. long continuation: from each start state the 4 siblings continue for H = 10 counted calls (to the end of the
#      40-call budget if fewer remain), not ending at the first feasible design; after it a repair-origin continuation
#      earns the improve formula. Only the branch decision (j = 0) is trained; its return is the undiscounted sum of the
#      continuation's rewards (gamma 1); later decisions are sampled by the same policy and take no gradient.
#   B. 64 start states x 4 siblings = at most 256 trained rows, one optimizer step per update
#   C. estimator h: scale-down only (estimator c's per-cell divisor and clip), no up-weight; ranges from j = 0 rows,
#      the first update's S = its own ranges (adv_scale.json written here with S empty, gain 1.0)
#   D. loss aggregation token-mean
#   E. KL to merged_run3 (LoRA adapter off), low_var_kl, coefficient 0.05
#   F. lr 1e-5 constant, betas [.9, .95], bypass_mode true, the sampler (mix1 halves at 16 draws per family: 8 fixed with
#      one reserved start per target stratum + 8 learner), pool_r3h_9b = pool_r3_9b without the 11 add-on T2 problems
#      within one thickness point of a held-out NACA code (8,436 entries, sha1 f3c8d4d2; s_P and family units frozen)
# Code = $R9/impl_r3h: a copy of impl_r3 with dopt_rl/{harness_worker,reward,agent_loop,pool,adv,trainer}.py and
# configs/{b1_9b.yaml,agent_loops_9b.yaml} replaced and configs/adv_scale_seed_9b_r3h.json added (MD5SUMS in the dir).
# The stage script is impl_r3h's copy of scripts/b1_stage_9b.sh (md5 78b6d004, unchanged): CHAIN_DIR/USR1 -> rc 75
# (resumes from the last checkpoint), progress rule / $R9/run3/STOP_REQUEST -> DONE + rc 0, refuses any path inside
# $W/dopt_b1 (rc 9), backs every checkpoint up to gdrive:dopt_backup/orchard/project/dopt_b1_9b/run3.
# Pool: $R9/pool_r3h_9b, else fetched by b1_stage_9b.sh from gdrive:dopt_backup/trace/scratch/dopt/b1/pool_r3h_9b.
# Exit codes: those of b1_stage_9b.sh (0 finished, 5 pool / merged weights / impl_r3h missing, 7 trainer failed,
# 9 a path inside dopt_b1, 75 time limit), 2 SWITCH.env missing.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CONF=$R9/SWITCH.env
IMPL=$R9/impl_r3h
RUN=$R9/run3
POOL=$R9/pool_r3h_9b
DREL=trace/scratch/dopt/b1/pool_r3h_9b
SEED=$IMPL/configs/adv_scale_seed_9b_r3h.json
log() { echo "$(date '+%F %T') [55_b1_9b_r3h] $*"; }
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
  && grep -q '^  adv_version: h ' $IMPL/configs/b1_9b.yaml \
  && grep -q '^  k_calls: 10 ' $IMPL/configs/agent_loops_9b.yaml \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh, $SEED, adv_version h in configs/b1_9b.yaml or k_calls 10 in configs/agent_loops_9b.yaml"; exit 5; }
rclone lsf gdrive:dopt_backup/$DREL/pool.jsonl --contimeout 30s --timeout 120s >/dev/null 2>&1 \
  || [ -s $POOL/pool.jsonl ] \
  || { log "ABORT: pool_r3h_9b is neither on Drive ($DREL) nor in $POOL"; exit 5; }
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
