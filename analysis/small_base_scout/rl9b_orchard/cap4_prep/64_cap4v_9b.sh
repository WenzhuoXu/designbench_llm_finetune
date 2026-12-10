#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): 9B RL cap4v = stage 64, capability stage 4 (C5, all families) with value / prover credit
# (coordinator 12-09 build order; roundtable 20261209-152850-77db P3 (B) CREDIT RULE and (C) CODE, with the order's edits 1-5).
# Installed in dopt_sft/stages 12-09 22:35 (coordinator INSTALL CONFIRMED; owner "都装啊"), after 63 (cap3 held-out). 6-call amendment
# (coordinator 12-10 build order; roundtable 20261209-233522-18c0, analysis/b27_eval_20261207/AMEND_cap4v_6call_20261210.md) below.
# Continues the start checkpoint's adapter, optimizer state, scheduler, RNG and sampler / learner pool; one LoRA, KL 0, lr 1e-5,
# one optimizer step per update, no fixed length (the progress rule ends the stage).
#   starts per update  64 x 4 siblings, 16 per family round robin, exact 8 fixed pool_r3h_9b / 8 learner per family,
#                      one reserved fixed start per eligible stratum (dopt_fix_per_stratum 1, fix_min_entries 20), phase and call
#                      bin of the other starts by the pool's UCB; no hand-set cell counts, no T3 anchor
#   window             every cell 6 charged calls / at most 7 decisions (repair ends at the first feasible design, any session at the
#                      episode end); learner-end prefixes need B - calls >= 2; call weight
#                      .3 + .7 (41 - c) / 40 in every cell
#   credit (estimator g, adv.py g block, trainer.py _g_*): per decision t, in S_fit units of the head (phase0)
#                      delta_t = w(c_abs) r_raw,t / S_fit + alpha (V_F(s_{t+1}) - V_F(s_t))   [V_F = 0 at a terminal state]
#                      + on the session's last decision alpha_mu (V_mu(s_end) - mean over the uid's valued sessions) / S_fit
#                      A_raw = 1[u = 0] sum_l delta_{t+l} (gamma = lambda = 1: every reply on its own reward-to-go); A_ret = A_raw -
#                      mean over siblings present at j (n_j >= 2; a lone sibling in an alpha_F = 0 cell: 0); divide by
#                      max(1, S_cell / S_ref), clip +-S_ref, re-centre,
#                      centred validity; adv_scale.json absent at the start (update 1 self-seeds); token-mean loss;
#                      ppo_mini_batch_size 448 (x 4 = 1,792 rows: one step)
#   value model        the eight V_F v4 instances ($VF, sha1 pinned; S_fit and alpha in their meta), CPU in the trainer process;
#                      features from the v4 extractor against the per-problem archive as it stood before the update (seed:
#                      ext_v4's archive + the start run's later updates), the update's designs then join it; after every
#                      update a background CPU refresh (refresh.py, 200 steps per instance, half the update's rows, half
#                      replay of complete non-rl rows of ext_v4) writes vf/models/step<N>; update N + 1 scores with the newest
#                      complete one. No new complete episodes of any policy.
#   prover (live)      only sessions whose start cell has alpha_mu > 0 (START.json cells; phase0 in the log header); K continuations
#                      x min(calls, calls left) from each such session's end state (T1 4 x 20, T2-T4 8 x 20), served
#                      on the trainer node (32 processes at nice 10 during generation, 32 more after it) and by companion
#                      preempt CPU jobs (scripts/prover_companion.sbatch, three kept queued or running); wait after generation
#                      at most 300 s; a session without all K results gets term 0 (counted in the update's log line).
#                      alpha_mu per family | head from the prover_fit report copied into the run dir at the first start
#                      ($PROVER_REPORT; 0 where absent; the copy is the run's for every later start)
#   progress           tag gpg_cap4v: per fixed-pool session sum of w(c_abs) r_raw / S_fit of its cell; mean over call bins, cells,
#                      families; progress_rule.py --window 6 --mode gpg_cap4v; DONE only on a rule stop or $RUN/STOP_REQUEST
# Start: $START_ENV (CAP4V_START_RUN = run dir, CAP4V_START_STEP = final | N; default cap3 final). Switch by writing a new file and
#   mv over it (never edit in place: NFS); b1_stage_9b.sh checks its sha1 every 30 s and exits 76 on a change, and this script then
#   sets $RUN aside as $RUN.aside_<time> and seeds again.
# Code = $R9/impl_cap4v (MD5SUMS checked). Run dir = $R9/cap4v, seeded by $IMPL/scripts/build_cap4v_seed.sh. The stage script is
#   impl_cap4v's scripts/b1_stage_9b.sh (P5's): CHAIN_DIR/USR1 -> rc 75 (resumes in the successor job), progress rule /
#   STOP_REQUEST -> DONE + rc 0, refuses any path inside $W/dopt_b1 (rc 9), backs every checkpoint up to
#   gdrive:dopt_backup/orchard/project/dopt_b1_9b/cap4v.
# Held-out measurement: stage 65 (65_evalcap4v_9b.sh, three seeds as 63) follows.
# Exit codes: those of b1_stage_9b.sh (0 finished, 5 pool / merged weights missing, 7 trainer failed, 9 a path inside dopt_b1,
# 75 time limit), 2 SWITCH.env / START file missing, 4 impl_cap4v fails MD5SUMS / its config lacks the cap4v keys / pool,
# value-model or ext_v4 sha1 differs / seed refused or check failed / start weights differ from cap1's.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CONF=$R9/SWITCH.env
IMPL=$R9/impl_cap4v
RUN=$R9/cap4v
PREP=$R9/cap4_prep
POOL=$R9/pool_r3h_9b
POOL_SHA1=f3c8d4d25a76eed74066c6a8e349ad714b34f95f
VF=$R9/vm_data/V_F_v4
VF_SHA1=3393dc09d8c6a399eca8f9612837d7532b8119fc   # alpha in meta by fit4 --realpha (coordinator 12-09 amendments)
EXT=$R9/vm_data/ext_v4
EXT_SHA1=ea642aa0a79b674431b9711ce1ea5de573d77629
PROVER_REPORT=$R9/vm_data/prover/run/prover_report.json
START_ENV=$PREP/START_cap4v.env
CFG=b1_9b_cap4v
log() { echo "$(date '+%F %T') [64_cap4v_9b] $*"; }
[ -s $CONF ] || { log "ABORT: $CONF missing (template dopt_sft/pending/SWITCH.env.template)"; exit 2; }
source $CONF
: "${MODEL:?SWITCH.env: MODEL unset}"
[ -s $START_ENV ] || { log "ABORT: $START_ENV missing"; exit 2; }
for p in "$IMPL" "$RUN" "$MODEL" "$POOL" "$VF" "$EXT"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
[ -s $MODEL/MERGE.json ] || { log "ABORT: merged start weights $MODEL/MERGE.json missing"; exit 5; }
[ -s $IMPL/scripts/b1_stage_9b.sh ] && [ -s $IMPL/scripts/build_cap4v_seed.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or scripts/build_cap4v_seed.sh, or fails its MD5SUMS"; exit 4; }
Y=$IMPL/configs/$CFG.yaml
grep -q '^  adv_version: g ' $Y \
  && grep -q '^  gae_lambda: 1.0 ' $Y \
  && grep -q '^  value_model_dir: ${oc.env:DOPT_B1_VF_MODELS}' $Y \
  && grep -q '^  prover_seeds: {T1: \[4, 20\], T2: \[8, 20\], T3: \[8, 20\], T4: \[8, 20\]}' $Y \
  && grep -q '^  prover_cap_s: 300 ' $Y \
  && grep -q '^  gamma: 1.0 ' $Y \
  && grep -q '^  train_batch_size: 64 ' $Y \
  && grep -q '^  dopt_fam_fix_lrn: {T1: \[8, 8\], T2: \[8, 8\], T3: \[8, 8\], T4: \[8, 8\]}' $Y \
  && grep -q '^  dopt_fix_per_stratum: 1 ' $Y \
  && ! grep -q '^  dopt_cell_counts:' $Y \
  && grep -q '^    n: 4 ' $Y \
  && grep -q '^    ppo_mini_batch_size: 448 ' $Y \
  && grep -q '^    loss_agg_mode: token-mean ' $Y \
  && grep -q '^  total_training_steps: 100000 ' $Y \
  && grep -q '^    use_kl_loss: false' $Y \
  && grep -q "agent_loops_9b_cap4v.yaml" $Y \
  && grep -q '^  k_calls: 6 ' $IMPL/configs/agent_loops_9b_cap4v.yaml \
  && grep -q '^  cell_windows: {} ' $IMPL/configs/agent_loops_9b_cap4v.yaml \
  && grep -q '^UTILITY = {"T4|improve": "log"}' $IMPL/dopt_rl/reward.py \
  || { log "ABORT: $Y lacks the cap4v keys or has a KL term"; exit 4; }
if [ -s $POOL/pool.jsonl ]; then
  [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] || { log "ABORT: $POOL/pool.jsonl sha1 is not $POOL_SHA1"; exit 4; }
else
  rclone lsf gdrive:dopt_backup/trace/scratch/dopt/b1/pool_r3h_9b/pool.jsonl --contimeout 30s --timeout 120s >/dev/null 2>&1 \
    || { log "ABORT: pool_r3h_9b is neither in $POOL nor on Drive (trace/scratch/dopt/b1/pool_r3h_9b)"; exit 5; }
fi
[ -s $VF/SHA1SUMS ] && [ "$(sha1sum < $VF/SHA1SUMS | cut -c1-40)" = "$VF_SHA1" ] && (cd $VF && sha1sum -c --quiet SHA1SUMS) \
  || { log "ABORT: value model $VF fails its SHA1SUMS or SHA1SUMS sha1 is not $VF_SHA1"; exit 4; }
[ -s $EXT/SHA1SUMS ] && [ "$(sha1sum < $EXT/SHA1SUMS | cut -c1-40)" = "$EXT_SHA1" ] && (cd $EXT && sha1sum -c --quiet SHA1SUMS) \
  || { log "ABORT: ext_v4 $EXT fails its SHA1SUMS or SHA1SUMS sha1 is not $EXT_SHA1"; exit 4; }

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
    CAP4V_START_RUN=$R9/cap3; CAP4V_START_STEP=final
    source $START_ENV
    log "seeding $RUN from $CAP4V_START_RUN step $CAP4V_START_STEP (START sha1 $START_SHA1)"
    SRC_RUN=$CAP4V_START_RUN SRC_STEP=$CAP4V_START_STEP RUN=$RUN START_SHA1=$START_SHA1 DOPT_B1_9B_IMPL=$IMPL VF_EXT=$EXT \
      bash $IMPL/scripts/build_cap4v_seed.sh || { log "ABORT: seed refused or failed"; exit 4; }
  fi
  mkdir -p $RUN/logs
  if [ ! -f $RUN/.seed_verified ]; then
    (cd $RUN && md5sum -c --quiet SEED.md5) > $RUN/logs/seed_check.log 2>&1 \
      || { log "ABORT: $RUN differs from its SEED.md5 ($RUN/logs/seed_check.log)"; exit 4; }
    touch $RUN/.seed_verified
    log "seed verified: $(wc -l < $RUN/SEED.md5) files = SEED.md5 ($(tr -d '\n' < $RUN/SEEDED_FROM.json | cut -c1-300))"
  fi
  # alpha_mu: the prover_fit report as it stands at the run's first start, kept for every later start
  if [ ! -f $RUN/prover_report.state ]; then
    if [ -s $PROVER_REPORT ]; then
      cp $PROVER_REPORT $RUN/prover_report.json.tmp && mv $RUN/prover_report.json.tmp $RUN/prover_report.json \
        && echo "copied $(date '+%FT%T') from $PROVER_REPORT sha1 $(sha1sum < $RUN/prover_report.json | cut -c1-40)" > $RUN/prover_report.state
    else
      echo "absent $(date '+%FT%T') ($PROVER_REPORT): alpha_mu 0 in every cell for this run" > $RUN/prover_report.state
    fi
    log "prover report: $(cat $RUN/prover_report.state)"
  fi
  PR_JSON=""; [ -s $RUN/prover_report.json ] && PR_JSON=$RUN/prover_report.json
  # the adapter was trained on cap1's start weights: the merged model must be the same one
  WANT=$(seeded cap1_start | awk '{print $1}')
  HAVE=$(basename $MODEL)
  [ -z "$WANT" ] || [ "$WANT" = "$HAVE" ] || { log "ABORT: SWITCH.env MODEL $HAVE is not cap1's start weights $WANT"; exit 4; }
  log "start: run $RUN, impl $IMPL, config $CFG, pool $POOL, value $VF, prover report ${PR_JSON:-none}, DOPT_B1_9B_MODEL=$MODEL, resume from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo '?')"
  export DOPT_B1_9B_MODEL=$MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL
  export DOPT_B1_9B_CONFIG_NAME=$CFG DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_cap4v
  export DOPT_B1_VF_MODELS=$VF DOPT_B1_VF_ARCHIVE=$RUN/vf/archive0 DOPT_B1_VF_REPLAY=$EXT
  export DOPT_B1_PROVER_REPORT=$PR_JSON DOPT_B1_PROVER_COMPANION=$IMPL/scripts/prover_companion.sbatch
  export DOPT_B1_START_ENV=$START_ENV DOPT_B1_START_SHA1=$(seeded start_env_sha1)
  export POOL_DREL=trace/scratch/dopt/b1/pool_r3h_9b POOL_WAIT_MIN=0
  bash $IMPL/scripts/b1_stage_9b.sh &
  CP=$!
  wait $CP; RC=$?
  CP=""
  [ $RC -eq 76 ] || exit $RC
  log "stage script exited 76 (start switched); re-seeding"
done
