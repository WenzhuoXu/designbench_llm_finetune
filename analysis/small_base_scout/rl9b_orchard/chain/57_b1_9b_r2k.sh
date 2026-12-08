#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): 9B RL run2k (coordinator 12-07 23:04) = run2's recipe continued from run2's
# global_step_24 (LoRA + Adam state + lr scheduler + RNG + sampler/learner pool, veRL resume_mode auto) with one change:
# a KL penalty to the SFT start, use_kl_loss true, kl_loss_coef 0.05 (config value), low_var_kl; reference = merged_run3
# with the RL adapter disabled (no reference model is built under LoRA). Everything else is run2's: 128 starts x 4,
# two-call window, estimator c, one optimizer step per update (ppo_mini_batch_size 384), lr 1e-5, mix1 pool_v1_9b,
# seq-mean-token-mean, bypass_mode false (old-log-prob pass, then the reference pass).
# Code = $R9/impl_r2k: impl_r2 with only configs/b1_9b.yaml changed (local overlay/configs/b1_9b_r2k.yaml); MD5SUMS checked.
# Run dir = $R9/run2k, pre-seeded by r2k_prep/build_run2k_seed.sh (global_step_24 from Drive, md5 = Orchard originals;
# adv_scale.json = run2's S after update 24, replayed and checked; trigger.json, fallback/, progress.jsonl <= 24,
# ckpt_backed.list = 24). Before the first start this stage checks $RUN/SEED.md5; run2's files are only read by the seed
# builder, never by this stage, so run2 needs no DONE here (chain order already puts 57 after 51).
# The stage script is impl_r2k's copy of scripts/b1_stage_9b.sh (md5 78b6d004, unchanged): CHAIN_DIR/USR1 -> rc 75
# (resumes from run2k's last checkpoint), progress rule / $R9/run2k/STOP_REQUEST -> DONE + rc 0, refuses any path
# inside $W/dopt_b1 (rc 9), backs every new checkpoint up to gdrive:dopt_backup/orchard/project/dopt_b1_9b/run2k.
# Exit codes: those of b1_stage_9b.sh (0 finished, 5 pool / merged weights / impl_r2k missing, 7 trainer failed,
# 9 a path inside dopt_b1, 75 time limit), 2 SWITCH.env missing, 4 run2k not seeded or seed check failed.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CONF=$R9/SWITCH.env
IMPL=$R9/impl_r2k
RUN=$R9/run2k
log() { echo "$(date '+%F %T') [57_b1_9b_r2k] $*"; }
[ -s $CONF ] || { log "ABORT: $CONF missing (template dopt_sft/pending/SWITCH.env.template)"; exit 2; }
source $CONF
: "${MODEL:?SWITCH.env: MODEL unset}"
for p in "$IMPL" "$RUN" "$MODEL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
[ -s $MODEL/MERGE.json ] || { log "ABORT: merged start weights $MODEL/MERGE.json missing"; exit 5; }
[ -s $IMPL/scripts/b1_stage_9b.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  && grep -q '^    use_kl_loss: true' $IMPL/configs/b1_9b.yaml && grep -q '^    kl_loss_coef: ' $IMPL/configs/b1_9b.yaml \
  || { log "ABORT: $IMPL fails its MD5SUMS or lacks use_kl_loss true / kl_loss_coef in configs/b1_9b.yaml"; exit 5; }
rclone lsf gdrive:dopt_backup/trace/scratch/dopt/b1/pool_v1_9b/pool.jsonl --contimeout 30s --timeout 120s >/dev/null 2>&1 \
  || [ -s $R9/pool_v1_9b/pool.jsonl ] \
  || { log "ABORT: pool_v1_9b is neither on Drive (trace/scratch/dopt/b1/pool_v1_9b) nor in $R9/pool_v1_9b"; exit 5; }
[ -f $RUN/SEEDED_FROM.json ] && [ -f $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ] && [ -f $RUN/adv_scale.json ] \
  || { log "ABORT: $RUN is not seeded (run $R9/r2k_prep/build_run2k_seed.sh first)"; exit 4; }
if [ ! -f $RUN/.seed_verified ]; then
  (cd $RUN && md5sum -c --quiet SEED.md5) > $RUN/logs/seed_check.log 2>&1 \
    || { log "ABORT: $RUN differs from its SEED.md5 ($RUN/logs/seed_check.log)"; exit 4; }
  touch $RUN/.seed_verified
  log "seed verified: $(wc -l < $RUN/SEED.md5) files = SEED.md5 ($(tr -d '\n' < $RUN/SEEDED_FROM.json | cut -c1-200))"
fi
log "start: run $RUN, impl $IMPL, DOPT_B1_9B_MODEL=$MODEL, kl_loss_coef $(grep -m1 '^    kl_loss_coef:' $IMPL/configs/b1_9b.yaml | awk '{print $2}'), resume from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt)"
export DOPT_B1_9B_MODEL=$MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN POOL_WAIT_MIN=0
exec bash $IMPL/scripts/b1_stage_9b.sh
