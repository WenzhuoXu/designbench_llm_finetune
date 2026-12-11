#!/bin/bash
# cap5fv2 = stage 68 (coordinator 12-11 late morning; gemini_cap5fv_freeze_20261211.md section 3 as amended by
# attack_cap5fv_fallback_20261211.md "Needs amending" 1-3, 5): 66_cap5fv_9b.sh with new names only (impl_cap5fv2, harness_cap5fv2,
# run dir cap5fv2, progress tag gpg_cap5fv2). impl_cap5fv2 = impl_cap5fv (commit e9ad21f fix included) with the raw-incumbent
# fallback in dopt_vm/handoff.py; harness_cap5fv2 carries the changed T4 sentence. Same start pair, same configs. 66_cap5fv_9b.sh:
# DRAFT, NOT INSTALLED (coordinator 12-11 phases 1-2). Chain stage (dopt_sft/chain_v3.sh): 9B RL cap5fv2 = stage 68, T4
# composition edits paid by the value the bounded numerical optimizer reaches from the hand-off design
# (PLAN_cap5fv_20261211.md; Gemini round 2 section 3 as changed by round 3 sections 2, 4, 5; attack A2, A3, A5-A11, A13-A15).
# 64_cap4v_9b.sh with the A9 changes:
#   code      $R9/impl_cap5fv2 (MD5SUMS checked; impl_cap4v untouched), exported as DOPT_B1_9B_IMPL (the companion reads it)
#   harness   $R9/harness_cap5fv2 = $R9/harness (dopt 55159df) with dopt/context.py's T4 hand-off sentence switch
#             (HARNESS_CAP5FV2.md5 checked), exported as DOPT_B1_9B_HARNESS; $R9/harness, which stages 64, 65 and 70 read, is
#             not touched
#   run dir   $R9/cap5fv2, seeded once by $IMPL/scripts/build_cap5fv_seed.sh: trigger.json gpg, vf/archive0 = ext_v4, the
#             start pair in SEEDED_FROM.json, no checkpoint / progress.jsonl / adv_scale.json; DOPT_B1_ADV_SEED=none
#   start     ONE parameter pair fixed before update 1 (phase 2 item 6), no switch after it:
#               START_MODEL        merged model directory holding MERGE.json (default merged cap1 step 20)
#               BASELINE_EPISODES  that start's stored three-seed held-out episodes (default cap1's meas_rl9b_cap20_s3/runs/sft)
#             For merged cap4v final as the pair: START_MODEL=$EV/merged_cap<N> (stage 65's merge, MERGE.json) and
#             BASELINE_EPISODES=$EV/meas_rl9b_cap<N>/runs/sft (EV = rl9beval_orch/drc/rl9beval), set when the install order
#             names it. START_MODEL is exported as DOPT_B1_9B_MODEL (-> QWEN38_27B = model.path: fresh LoRA r64/a128 on it,
#             KL reference = the adapter-off pass on it); no SWITCH.env MODEL, no start-switch loop, no prover-report copy.
#             Its SHA1SUMS ($START_MODEL.SHA1SUMS) is written when absent at seed time and checked at every start.
#   config    b1_9b_cap5fv.yaml (greps below), progress tag gpg_cap5fv2, window 6
# Exit codes: those of b1_stage_9b.sh (0 finished, 5 pool / merged weights missing, 6 bundle python lacks the finisher / scipy,
# 7 trainer failed, 9 a path inside dopt_b1, 75 time limit), 4 impl_cap5fv2 / harness_cap5fv2 fail their md5s, the config lacks
# the cap5fv2 keys, pool / value-model / ext_v4 / start-model sha1 differs, the seed was refused, or SEEDED_FROM.json lacks the pair.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
EV=$R9/rl9beval_orch/drc/rl9beval
IMPL=$R9/impl_cap5fv2
HARN=$R9/harness_cap5fv2
RUN=$R9/cap5fv2
START_MODEL=${START_MODEL:-$R9/merged_cap1_s20}
BASELINE_EPISODES=${BASELINE_EPISODES:-$EV/meas_rl9b_cap20_s3/runs/sft}
POOL=$R9/pool_r3h_9b
POOL_SHA1=f3c8d4d25a76eed74066c6a8e349ad714b34f95f
VF=$R9/vm_data/V_F_v4
VF_SHA1=3393dc09d8c6a399eca8f9612837d7532b8119fc
EXT=$R9/vm_data/ext_v4
EXT_SHA1=ea642aa0a79b674431b9711ce1ea5de573d77629
CFG=b1_9b_cap5fv
log() { echo "$(date '+%F %T') [68_cap5fv2_9b] $*"; }
if [ -f $RUN/SEEDED_FROM.json ]; then                 # a seeded run keeps its pair, whatever the environment says
  read -r START_MODEL BASELINE_EPISODES < <(python3 -c "import json, sys; d = json.load(open(sys.argv[1])); print(d['start_model'], d['baseline_episodes'])" $RUN/SEEDED_FROM.json) \
    || { log "ABORT: $RUN/SEEDED_FROM.json has no start pair"; exit 4; }
fi
for p in "$IMPL" "$HARN" "$RUN" "$START_MODEL" "$BASELINE_EPISODES" "$POOL" "$VF" "$EXT"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
[ -s $START_MODEL/MERGE.json ] || { log "ABORT: merged start weights $START_MODEL/MERGE.json missing"; exit 5; }
[ -s $IMPL/scripts/b1_stage_9b.sh ] && [ -s $IMPL/scripts/build_cap5fv_seed.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or scripts/build_cap5fv_seed.sh, or fails its MD5SUMS"; exit 4; }
[ -f $HARN/dopt/FORMAT_V2 ] && (cd $HARN && md5sum -c --quiet HARNESS_CAP5FV2.md5) \
  || { log "ABORT: $HARN lacks dopt/FORMAT_V2 or fails HARNESS_CAP5FV2.md5"; exit 4; }
Y=$IMPL/configs/$CFG.yaml
A=$IMPL/configs/agent_loops_9b_cap5fv.yaml
grep -q '^  adv_version: g ' $Y \
  && grep -q '^  gae_lambda: 1.0 ' $Y \
  && ! grep -q '^  gae_lambda_cells:' $Y \
  && grep -q '^  value_model_dir: ${oc.env:DOPT_B1_VF_MODELS}' $Y \
  && grep -q '^  value_refresh_steps: 0 ' $Y \
  && grep -q '^  prover_report: "" ' $Y \
  && grep -q '^  prover_procs_gen: 16 ' $Y \
  && grep -q '^  prover_procs_tail: 16 ' $Y \
  && grep -q '^  prover_cap_s: ' $Y \
  && grep -q '^  finisher_cells: \["T4|improve", "T4|repair"\] ' $Y \
  && grep -q '^  finisher_cfg: {T4: \[1000, 600.0\]} ' $Y \
  && grep -q '^  gamma: 1.0 ' $Y \
  && grep -q '^  train_batch_size: 64 ' $Y \
  && grep -q '^  dopt_cell_counts: ' $Y \
  && grep -q '^  dopt_cell_min_remaining: {T4|improve: 3} ' $Y \
  && ! grep -q '^  dopt_fam_fix_lrn:' $Y \
  && grep -q '^    n: 4 ' $Y \
  && grep -q '^    ppo_mini_batch_size: 400 ' $Y \
  && grep -q '^    loss_agg_mode: token-mean ' $Y \
  && grep -q '^    use_kl_loss: true ' $Y \
  && grep -q '^    kl_loss_coef: 0.01$' $Y \
  && grep -q '^    kl_loss_type: low_var_kl$' $Y \
  && grep -q '^    lora_adapter_path: null ' $Y \
  && grep -q "agent_loops_9b_cap5fv.yaml" $Y \
  && grep -q '^  k_calls: 6 ' $A \
  && grep -q '^  cell_windows: {"T4|improve": \[3, 4\]} ' $A \
  && grep -q '^  t4_handoff_text: true ' $A \
  || { log "ABORT: $Y / $A lack the cap5fv2 keys"; exit 4; }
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

if [ ! -f $RUN/SEEDED_FROM.json ]; then
  [ -e $RUN ] && { log "ABORT: $RUN exists but is not seeded (no SEEDED_FROM.json); left as is"; exit 4; }
  if [ ! -s $START_MODEL.SHA1SUMS ]; then
    (cd $START_MODEL && sha1sum $(ls | sort)) > $START_MODEL.SHA1SUMS.tmp.$$ && mv $START_MODEL.SHA1SUMS.tmp.$$ $START_MODEL.SHA1SUMS \
      || { log "ABORT: sha1 of $START_MODEL failed"; exit 4; }
    log "start model sha1s written: $START_MODEL.SHA1SUMS ($(wc -l < $START_MODEL.SHA1SUMS) files)"
  fi
  log "seeding $RUN: fresh LoRA on $START_MODEL, baseline episodes $BASELINE_EPISODES"
  RUN=$RUN START_MODEL=$START_MODEL BASELINE_EPISODES=$BASELINE_EPISODES VF_EXT=$EXT bash $IMPL/scripts/build_cap5fv_seed.sh \
    || { log "ABORT: seed refused or failed"; exit 4; }
fi
(cd $START_MODEL && sha1sum -c --quiet $START_MODEL.SHA1SUMS) || { log "ABORT: $START_MODEL differs from $START_MODEL.SHA1SUMS"; exit 4; }
mkdir -p $RUN/logs
if [ ! -f $RUN/.seed_verified ]; then
  (cd $RUN && md5sum -c --quiet SEED.md5) > $RUN/logs/seed_check.log 2>&1 \
    || { log "ABORT: $RUN differs from its SEED.md5 ($RUN/logs/seed_check.log)"; exit 4; }
  touch $RUN/.seed_verified
  log "seed verified: $(wc -l < $RUN/SEED.md5) files = SEED.md5 ($(tr -d '\n' < $RUN/SEEDED_FROM.json | cut -c1-400))"
fi
log "start: run $RUN, impl $IMPL, harness $HARN, config $CFG, pool $POOL, value $VF, start pair ($START_MODEL, $BASELINE_EPISODES), resume from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)"
export DOPT_B1_9B_MODEL=$START_MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_HARNESS=$HARN DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL
export DOPT_B1_9B_CONFIG_NAME=$CFG DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_cap5fv2 DOPT_B1_ADV_SEED=none
export DOPT_B1_VF_MODELS=$VF DOPT_B1_VF_ARCHIVE=$RUN/vf/archive0 DOPT_B1_VF_REPLAY=$EXT
export DOPT_B1_PROVER_REPORT="" DOPT_B1_PROVER_COMPANION=$IMPL/scripts/prover_companion.sbatch
unset DOPT_B1_START_ENV DOPT_B1_START_SHA1
export POOL_DREL=trace/scratch/dopt/b1/pool_r3h_9b POOL_WAIT_MIN=0
CP=""
trap 'log "TERM/INT: forwarding to the stage script"; [ -n "$CP" ] && kill -TERM $CP 2>/dev/null && wait $CP; exit 75' TERM INT
bash $IMPL/scripts/b1_stage_9b.sh &
CP=$!
wait $CP; RC=$?
exit $RC
