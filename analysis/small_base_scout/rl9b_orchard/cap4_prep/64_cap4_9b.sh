#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): 9B RL cap4 = capability stage 4 (coordinator 12-09; analysis/b27_eval_20261207/
# PLAN_cap4_20261209.md = roundtable 20261209-144137-edd4 P5 + three amendments). Continues the start checkpoint's adapter,
# optimizer state, scheduler, RNG, sampler / learner pool and per-cell scale, one LoRA, KL 0, lr 1e-5, one optimizer step
# per update, no fixed length (the progress rule ends the stage).
#   starts per update (96 x 8 siblings), exact half fixed pool_r3h_9b / half learner per cell, same-cell fallback, no T3 anchor:
#     NOT RECOVERED  T4 improve 16 sheets + 16 bare, T2 improve 24, T1 improve 16, T3 improve 12
#     RECOVERED      T4 improve 18 + 18, T1 improve 18, T3 improve 18, T2 improve 12 (cap2's cell: 5 calls / 10 decisions,
#                    absolute call weight, gamma 1, first reply only)
#     both           repair T1 4, T3 2, T4 4, T2 2 (cap1's 2 calls / 3 decisions, gamma .95, end at the first feasible design)
#   windows: T1 / T3 / T4 improve 2 calls / 3 decisions, T2 improve 3 / 5 (NR) or 5 / 10 (REC); min remaining calls 2 (T2: 3 / 5)
#   credit (estimator v): j = 0 of every session 2 (R_0 - sibling mean); j = 1 of the new-credit improve cells
#     R_1 - S_fit,cell x V(x_1) centred on the siblings present at j = 1 (a singleton keeps its residual); gamma .5 returns;
#     invalid reply R = 0; j >= 2 not trained; divide by max(1, S_cell / S_ref), clip +-S_ref, re-centre where n_j >= 2,
#     centred validity; the four improve cells re-seed S once; token-mean loss; ppo_mini_batch_size 180 (one step)
#   V = $VALUE (training-only, scripts/fit_value.py --balance cell, CPU slurm job 184206; the actor never sees or calls it;
#     fit report value_v1_cell/fit_report.md), sha1 pinned below
#   progress: tag gpg_cap4 (trainer.py: per fixed-pool session of the four improve cells sum of w(c_abs) x r_raw over the S
#     frozen at the cell's re-seed; call-bin strata, then cells), progress_rule.py --window 6 --mode gpg_cap4; DONE only on
#     a rule stop or $RUN/STOP_REQUEST (a trainer exit at its step ceiling restarts the phase)
# Branch: $BRANCH_VALUE holds cap2's three-seed paired T2 after-feasibility part against cs3 (eval job 184111; JUDGEMENT.md);
#   RECOVERED iff >= -.010 -> configs/b1_9b_cap4rec.yaml, else configs/b1_9b_cap4nr.yaml. Refused (exit 2) while the file is
#   missing. The branch is fixed when the run dir is seeded; a later different value is refused (exit 4).
# Start: $START_ENV (CAP4_START_RUN = run dir, CAP4_START_STEP = final | N; default cap3 final). Switch it by writing a new
#   file and mv over START.env (never edit in place: NFS). While the stage runs, b1_stage_9b.sh checks the file's sha1 every
#   30 s; on a change it stops the trainer (exit 76) and this script sets $RUN aside as $RUN.aside_<time> and seeds again from
#   the new start. A change while no job runs is handled the same way at the next start.
# Code = $R9/impl_cap4 (impl_cap3 + cap4 changes; CAP4.md, CAP4_INSTALL.md); MD5SUMS checked.
# Run dir = $R9/cap4, seeded by $IMPL/scripts/build_cap4_seed.sh (start run's files only read).
# The stage script is impl_cap4's scripts/b1_stage_9b.sh: CHAIN_DIR/USR1 -> rc 75 (resumes from cap4's last checkpoint in
# the successor job), progress rule / STOP_REQUEST -> DONE + rc 0, refuses any path inside $W/dopt_b1 (rc 9), backs every
# checkpoint up to gdrive:dopt_backup/orchard/project/dopt_b1_9b/cap4.
# Exit codes: those of b1_stage_9b.sh (0 finished, 5 pool / merged weights missing, 7 trainer failed, 9 a path inside
# dopt_b1, 75 time limit), 2 SWITCH.env / START.env / branch value missing, 4 impl_cap4 fails MD5SUMS / its config lacks the
# cap4 keys / pool or value-model sha1 differs / branch changed after seeding / seed refused or check failed / start weights
# differ from cap1's.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CONF=$R9/SWITCH.env
IMPL=$R9/impl_cap4
RUN=$R9/cap4
PREP=$R9/cap4_prep
POOL=$R9/pool_r3h_9b
POOL_SHA1=f3c8d4d25a76eed74066c6a8e349ad714b34f95f
VALUE=$PREP/value_v1_cell/value_model.json
VALUE_SHA1=85d69b6eb6d3fa274a138e3961975d24222f0205
START_ENV=$PREP/START.env
BRANCH_VALUE=$PREP/T2_AFTER_FEAS.txt
log() { echo "$(date '+%F %T') [64_cap4_9b] $*"; }
[ -s $CONF ] || { log "ABORT: $CONF missing (template dopt_sft/pending/SWITCH.env.template)"; exit 2; }
source $CONF
: "${MODEL:?SWITCH.env: MODEL unset}"
[ -s $START_ENV ] || { log "ABORT: $START_ENV missing"; exit 2; }
[ -s $BRANCH_VALUE ] || { log "ABORT: branch value $BRANCH_VALUE missing (cap2's T2 after-feasibility part, job 184111)"; exit 2; }
V2=$(awk '!/^#/ && NF {print $1; exit}' $BRANCH_VALUE)
BR=$(python3 -c "import sys; v = float(sys.argv[1]); print('rec' if v >= -0.010 else 'nr')" "$V2" 2>/dev/null) \
  || { log "ABORT: $BRANCH_VALUE holds '$V2', not a number"; exit 2; }
CFG=b1_9b_cap4$BR
for p in "$IMPL" "$RUN" "$MODEL" "$POOL" "$VALUE"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
[ -s $MODEL/MERGE.json ] || { log "ABORT: merged start weights $MODEL/MERGE.json missing"; exit 5; }
[ -s $IMPL/scripts/b1_stage_9b.sh ] && [ -s $IMPL/scripts/build_cap4_seed.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or scripts/build_cap4_seed.sh, or fails its MD5SUMS"; exit 4; }
Y=$IMPL/configs/$CFG.yaml
grep -q '^  adv_version: v ' $Y \
  && grep -q '^  value_model_path: ${oc.env:DOPT_B1_VALUE_MODEL,""}' $Y \
  && grep -q '^  adv_reseed_cells: \["T1|improve", "T2|improve", "T3|improve", "T4|improve"\]' $Y \
  && grep -q '^  progress_cells: \["T1|improve", "T2|improve", "T3|improve", "T4|improve"\]' $Y \
  && grep -q '^  train_batch_size: 96 ' $Y \
  && grep -q '^    n: 8 ' $Y \
  && grep -q '^    ppo_mini_batch_size: 180 ' $Y \
  && grep -q '^    loss_agg_mode: token-mean ' $Y \
  && grep -q '^  total_training_steps: 100000 ' $Y \
  && grep -q '^    use_kl_loss: false' $Y \
  && grep -q "agent_loops_9b_cap4$BR.yaml" $Y \
  && ! grep -q 'T3|anchor' <(grep '^  dopt_cell_counts:' $Y) \
  && grep -q '^UTILITY = {"T4|improve": "log"}' $IMPL/dopt_rl/reward.py \
  || { log "ABORT: $Y lacks the cap4 keys or has a KL term"; exit 4; }
if [ -s $POOL/pool.jsonl ]; then
  [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] || { log "ABORT: $POOL/pool.jsonl sha1 is not $POOL_SHA1"; exit 4; }
else
  rclone lsf gdrive:dopt_backup/trace/scratch/dopt/b1/pool_r3h_9b/pool.jsonl --contimeout 30s --timeout 120s >/dev/null 2>&1 \
    || { log "ABORT: pool_r3h_9b is neither in $POOL nor on Drive (trace/scratch/dopt/b1/pool_r3h_9b)"; exit 5; }
fi
[ -s $VALUE ] && [ "$(sha1sum < $VALUE | cut -c1-40)" = "$VALUE_SHA1" ] \
  || { log "ABORT: value model $VALUE missing or its sha1 is not $VALUE_SHA1"; exit 4; }
log "branch $BR ($BRANCH_VALUE = $V2; RECOVERED iff >= -.010), config $CFG"

seeded() { python3 -c "import json, sys; print(json.load(open('$RUN/SEEDED_FROM.json')).get(sys.argv[1], ''))" "$1" 2>/dev/null; }
CP=""
trap 'log "TERM/INT: forwarding to the stage script"; [ -n "$CP" ] && kill -TERM $CP 2>/dev/null && wait $CP; exit 75' TERM INT
while true; do
  START_SHA1=$(sha1sum < $START_ENV | cut -c1-40)
  if [ -f $RUN/SEEDED_FROM.json ] && [ "$(seeded start_env_sha1)" != "$START_SHA1" ]; then
    A=$RUN.aside_$(date +%Y%m%d_%H%M%S)
    log "start switched: $START_ENV sha1 $START_SHA1, run dir seeded from $(seeded start_env_sha1) ($(seeded seeded_from)); setting $RUN aside as $A"
    mv $RUN $A || { log "ABORT: mv $RUN $A failed"; exit 4; }
  fi
  if [ ! -f $RUN/SEEDED_FROM.json ]; then
    [ -e $RUN ] && { log "ABORT: $RUN exists but is not seeded (no SEEDED_FROM.json); left as is"; exit 4; }
    CAP4_START_RUN=$R9/cap3; CAP4_START_STEP=final
    source $START_ENV
    log "seeding $RUN from $CAP4_START_RUN step $CAP4_START_STEP (START.env sha1 $START_SHA1), branch $BR"
    SRC_RUN=$CAP4_START_RUN SRC_STEP=$CAP4_START_STEP RUN=$RUN BRANCH=$BR START_SHA1=$START_SHA1 \
      bash $IMPL/scripts/build_cap4_seed.sh || { log "ABORT: seed refused or failed"; exit 4; }
  fi
  [ "$(seeded branch)" = "$BR" ] || { log "ABORT: $RUN was seeded for branch $(seeded branch), $BRANCH_VALUE now gives $BR"; exit 4; }
  mkdir -p $RUN/logs
  if [ ! -f $RUN/.seed_verified ]; then
    (cd $RUN && md5sum -c --quiet SEED.md5) > $RUN/logs/seed_check.log 2>&1 \
      || { log "ABORT: $RUN differs from its SEED.md5 ($RUN/logs/seed_check.log)"; exit 4; }
    touch $RUN/.seed_verified
    log "seed verified: $(wc -l < $RUN/SEED.md5) files = SEED.md5 ($(tr -d '\n' < $RUN/SEEDED_FROM.json | cut -c1-300))"
  fi
  # the adapter was trained on cap1's start weights: the merged model must be the same one
  WANT=$(seeded cap1_start | awk '{print $1}')
  HAVE=$(basename $MODEL)
  [ -z "$WANT" ] || [ "$WANT" = "$HAVE" ] || { log "ABORT: SWITCH.env MODEL $HAVE is not cap1's start weights $WANT"; exit 4; }
  log "start: run $RUN, impl $IMPL, config $CFG, pool $POOL, value $VALUE, DOPT_B1_9B_MODEL=$MODEL, resume from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo '?')"
  export DOPT_B1_9B_MODEL=$MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL
  export DOPT_B1_9B_CONFIG_NAME=$CFG DOPT_B1_VALUE_MODEL=$VALUE DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_cap4
  export DOPT_B1_START_ENV=$START_ENV DOPT_B1_START_SHA1=$(seeded start_env_sha1)
  export POOL_DREL=trace/scratch/dopt/b1/pool_r3h_9b POOL_WAIT_MIN=0
  bash $IMPL/scripts/b1_stage_9b.sh &
  CP=$!
  wait $CP; RC=$?
  CP=""
  [ $RC -eq 76 ] || exit $RC
  log "stage script exited 76 (start switched); re-seeding"
done
