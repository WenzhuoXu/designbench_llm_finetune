#!/bin/bash
# run_98t_mfr1.sh: the body of stage 98t_mfr1_9b (path stage 11 = mfr1; coordinator 12-21; STAGE11_GEMINI.md sections 3
# and 5 with its "Coordinator gate (12-21)"). Built by mfr1_prep/make_stage_mfr1.py from cbr1_prep/run_98r_cbr1.sh.
#   code     $R9/impl_mfr1 (= impl_cbr1 with: budget-closed groups (model-caused failures stay members at G+ = 0,
#            D = min(0, D)), unclipped per-cell RMS scale to sigma_ref = the cells' median, trajectory-level DAPO term
#            -sigma_ref x ramp centred over the members; T3|improve full H = 4 on gate-open windows, trained turns
#            j <= j_end at w_row = 1 / (j_end + 1); frontier-first archive draws (T3|improve, T1pub|repair); E_c draws by
#            G+(tau*); T2pub|anchor KL-only rows; impl_mfr1/MD5SUMS)
#   draw     64 starts x 8 sessions an update by mfr1/QUOTAS.json (= mfr1_prep/QUOTAS_mfr1.json: T3|improve 24, T1pub|repair
#            16, T3|repair 7, T4|improve 8, T4|repair 5, T2pub|anchor 4)
#   pool     $R9/pool_pkb1 (sha1 in mfr1_prep/SPEC.env); anchor starts mfr1_prep/anchor_t2pub/pool.jsonl (ANCHOR.md5)
#   run dir  $R9/mfr1 (fresh LoRA r64 / a128 on START_MODEL, KL .05 low_var_kl to START_MODEL, lr 1e-5, token-mean)
#   start    mfr1/START.env (merged_fcr1g17)
# Stop: the progress rule (mode gpg_mix1_mfr1, window 6, v_hat of the members' first rows of fixed-pool RL starts, replay,
# archive and anchor starts excluded), the think line (two updates above .15 over the 5 RL cells), or touch
# dopt_b1_9b/mfr1/STOP_REQUEST. Held-out: 98u_evalmfr1_9b. Phase times of update 1 in mfr1/phase_times_mfr1.txt.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
P=$R9/rs1_prep
PK=$R9/pkb1_prep
X=$R9/mfr1_prep
IMPL=$R9/impl_mfr1
HARN=$R9/harness_rs1
POOL=$R9/pool_pkb1
RUN=$R9/mfr1
KIT=$R9/t4d1_prep/kit
SITE=$R9/t4d1_prep/site
KIT3=$PK/kit_t3
T1C=$R9/lab27/t1c
ME=98t_mfr1_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
[ -f $RUN/DONE ] && { log "$RUN/DONE exists (mfr1 ended by its own rule): nothing to do"; exit 0; }
[ -s $X/QUOTAS_mfr1.json ] || { log "ABORT: $X/QUOTAS_mfr1.json missing"; exit 3; }
ANCH=$X/anchor_t2pub/pool.jsonl
[ -s $ANCH ] && (cd / && md5sum -c --quiet $X/ANCHOR.md5) || { log "ABORT: $ANCH missing or fails $X/ANCHOR.md5"; exit 3; }
ASEED=$X/arch_seed/arch_seed.jsonl
[ -s $ASEED ] && (cd / && md5sum -c --quiet $X/ARCH_SEED.md5) || { log "ABORT: $ASEED missing or fails $X/ARCH_SEED.md5"; exit 3; }
source $X/SPEC.env
: "${POOL_SHA1:?SPEC.env: POOL_SHA1 unset}" "${FAMILIES:?SPEC.env: FAMILIES unset}"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
[ -s $IMPL/scripts/b1_stage_9b.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or fails its MD5SUMS"; exit 4; }
Y=$IMPL/configs/b1_9b_mfr1.yaml
grep -q '^    use_kl_loss: true' $Y && grep -q '^    kl_loss_coef: 0.05' $Y && grep -q '^  save_freq: 1' $Y \
  && grep -q '^    enable_sleep_mode: true' $Y && grep -q '^    enforce_eager: false' $Y && grep -q '^  adv_version: mfr1' $Y \
  && grep -q '^  dopt_flat_replay:' $Y && ! grep -q '^  dopt_cell_tree:' $Y && grep -q '^    ppo_mini_batch_size: 256 ' $Y && grep -q '^        DOPT_TXR1_DEFER: "1"' $Y \
  && grep -q '^  exr1: true' $Y && grep -q '^  fcr1_all_turns: \["T3|improve"\]' $Y && grep -q '^  cbr1: true' $Y && grep -q '^      loss_mode: dopt_gpg_fcr1 ' $Y && grep -q '^  dopt_families: \[T1pub, T3, T4\]' $Y \
  && grep -q '^  dopt_cell_value: {T3: {improve: mfr1}}' $Y && grep -q '^  dopt_arch_frontier:' $Y && grep -q '^  dopt_anchor_pool:' $Y && [ -s $IMPL/configs/q_table_fcr1.json ] && [ -s $IMPL/configs/s_table_exr1.json ] \
  || { log "ABORT: $Y lacks KL 0.05 / save_freq 1 / sleep mode / enforce_eager false / adv_version mfr1 / flat replay without trees / mini-batch 256 / exr1 / fcr1_all_turns T3|improve / cbr1 / cell value mfr1 / arch frontier / anchor pool / dopt_gpg_fcr1 / [T1pub, T3, T4], or a table is missing"; exit 4; }
(cd $HARN && md5sum -c --quiet $P/HARNESS_RS1.md5) || { log "ABORT: $HARN fails rs1_prep/HARNESS_RS1.md5"; exit 4; }
(cd $KIT && md5sum -c --quiet KIT.md5) || { log "ABORT: $KIT fails KIT.md5"; exit 4; }
(cd $KIT3 && md5sum -c --quiet KIT_T3.md5) && [ "$(readlink -f $KIT3/fin_bundle/harness)" = "$(readlink -f $HARN)" ] \
  || { log "ABORT: $KIT3 fails KIT_T3.md5 or fin_bundle/harness is not $HARN"; exit 4; }
(cd $T1C && md5sum -c --quiet $P/T1PUB_STACK.md5) || { log "ABORT: the T1pub stack fails $P/T1PUB_STACK.md5"; exit 4; }
[ -s $POOL/pool.jsonl ] && [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] \
  || { log "ABORT: $POOL/pool.jsonl missing or its sha1 is not $POOL_SHA1"; exit 4; }
FPY=$W/dopt/solvers/bin/python_pinned
( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$HARN:$IMPL $FPY -c "import quadprog, fin_t4d1, dopt_rl.fin_worker, dopt_rl.t4val, dopt_rl.t3val, dopt_rl.pkval, dopt_rl.t1tree, dopt_rl.t2val, dopt_rl.harness_worker" \
  && cd $KIT3 && PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT3 $FPY -c "import fin_t3f, dopt.families" ) > /tmp/${ME}_fin_$$.log 2>&1 \
  || { log "ABORT: a finisher does not import under $FPY ($(tail -1 /tmp/${ME}_fin_$$.log | cut -c1-300))"; exit 6; }
mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache
find $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache -name '*.lock' -delete 2>/dev/null   # locks a stopped job left
ST=$RUN/START.env
[ -s $ST ] || { log "ABORT: $ST missing (written at the build: merged_fcr1g17)"; exit 3; }
STSHA=$(sha1sum < $ST | cut -c1-40)
if [ -s $RUN/START_USED.sha1 ]; then
  [ "$(cat $RUN/START_USED.sha1)" = "$STSHA" ] || { log "ABORT: $ST changed since the run's first start"; exit 4; }
fi
unset START_MODEL START_NAME
source $ST
: "${START_MODEL:?START.env: START_MODEL unset}"
[ -s $START_MODEL/MERGE.json ] || { log "ABORT: start weights $START_MODEL/MERGE.json missing"; exit 5; }
for p in "$IMPL" "$HARN" "$POOL" "$RUN" "$START_MODEL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
Q=$RUN/QUOTAS.json
if [ ! -s $Q ]; then
  cp $X/QUOTAS_mfr1.json $Q.tmp && mv $Q.tmp $Q || { log "ABORT: could not place $Q"; exit 3; }
fi
# mfr1: the T3 finish cache starts from the merged stored finishes (mfr1_prep/fin_cache_t3, cbr1's included; never overwritten)
if [ ! -e $RUN/fin_cache_t3/.seeded ]; then
  (cd $X/fin_cache_t3 && find . -name '*.json' ! -name '*.tmp*' -print0 | while IFS= read -r -d '' f; do
     [ -e "$RUN/fin_cache_t3/$f" ] || { mkdir -p "$RUN/fin_cache_t3/$(dirname "$f")"; cp "$f" "$RUN/fin_cache_t3/$f.cp$$" && mv "$RUN/fin_cache_t3/$f.cp$$" "$RUN/fin_cache_t3/$f"; }
   done) && date > $RUN/fin_cache_t3/.seeded || { log "ABORT: could not seed $RUN/fin_cache_t3"; exit 3; }
  log "fin_cache_t3 seeded: $(find $RUN/fin_cache_t3 -name '*.json' | wc -l) stored finishes"
fi
log "quotas: $(python3 -c "import json; q=json.load(open('$Q')); print(q.get('cell_counts'), q.get('cell_fix_lrn'))" | cut -c1-900)"
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
[ -s $RUN/START_USED.sha1 ] || { echo "$STSHA" > $RUN/START_USED.sha1.tmp && mv $RUN/START_USED.sha1.tmp $RUN/START_USED.sha1 && cp $ST $RUN/START_USED.env; }
SM_BAD=$RUN/checks/start_model_${SLURM_JOB_ID:-x}.failed; rm -f $SM_BAD
if [ -s $START_MODEL.SHA1SUMS ]; then
  ( cd $START_MODEL && sha1sum -c --quiet $START_MODEL.SHA1SUMS > $RUN/checks/start_model_${SLURM_JOB_ID:-x}.log 2>&1 || touch $SM_BAD ) &
fi
if [ ! -f $RUN/adv_scale.json ] && [ ! -f $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ]; then
  cp $IMPL/configs/adv_scale_seed_pkb1.json $RUN/adv_scale.json.tmp && mv $RUN/adv_scale.json.tmp $RUN/adv_scale.json \
    || { log "ABORT: could not seed $RUN/adv_scale.json"; exit 5; }
  log "adv_scale.json seeded empty (every cell self-seeded)"
fi
HOST=$(hostname -s); D0=$RUN/checks/d0_$HOST; HC=""
if [ ! -f $D0.ok ]; then
  setsid bash $IMPL/scripts/host_solver_check.sh $HARN $RUN/checks $T1C/stack $T1C/data/train.jsonl $P/t1c_d0_ok.py ${HOST_CHECK_FILES:-} \
    > $RUN/checks/host_check_${SLURM_JOB_ID:-x}.log 2>&1 &
  HC=$!
  log "host solver lines started on $HOST (pid $HC)"
fi
log "start: run $RUN, impl $IMPL, harness $HARN, pool $POOL ($(wc -l < $POOL/pool.jsonl) prefixes), start '${START_NAME:-?}' $START_MODEL, resume from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)"
export DOPT_B1_9B_MODEL=$START_MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL DOPT_B1_9B_HARNESS=$HARN
export DOPT_B1_9B_FAMILIES="$FAMILIES" DOPT_B1_9B_CONFIG_NAME=b1_9b_mfr1 DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_mix1_mfr1 POOL_WAIT_MIN=0 POOL_DREL=orchard/project/dopt_b1_9b/pool_pkb1
export DOPT_B1_9B_T1PUB_STACK=$T1C/stack
export DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_CACHE=$RUN/fin_cache DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$SITE
export DOPT_PKB1_T3_KIT=$KIT3 DOPT_PKB1_T3_FIN_CACHE=$RUN/fin_cache_t3 DOPT_PKB1_QUOTAS=$Q
export DOPT_MFR1_ARCH_SEED=$ASEED DOPT_MFR1_ANCHOR_POOL=$ANCH
C0=0
export DOPT_T1P_SPEC_W=6 DOPT_T1P_SPEC_SLOTS=16
setsid bash $IMPL/scripts/b1_stage_9b.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; [ -n "$HC" ] && kill -TERM -- -$HC 2>/dev/null; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping at step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0) (resumable from the last checkpoint)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $D0.failed ]; then
    log "ABORT: host solver lines failed on $HOST: $(cat $D0.failed | cut -c1-300)"; stop_ep; exit 2
  fi
  if [ -e $SM_BAD ]; then
    log "ABORT: $START_MODEL fails $START_MODEL.SHA1SUMS"; stop_ep; exit 4
  fi
  # the think line: two updates in a row with think_budget above .15 (progress.jsonl, mode gpg_mix1_mfr1, one per step; T2pub|anchor rows out)
  if [ ! -e $RUN/STOP_REQUEST ] && [ -s $RUN/progress.jsonl ]; then
    TL=$(python3 -c "
import json, sys
xs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
xs = [x for x in xs if x.get('mode') == 'gpg_mix1_mfr1' and x.get('think_budget') is not None]
xs = sorted({x['step']: x for x in xs}.values(), key=lambda x: x['step'])   # one line per step (the last)
print('stop %s' % [(x['step'], round(x['think_budget'], 3)) for x in xs[-2:]] if len(xs) >= 2 and all(x['think_budget'] > 0.15 for x in xs[-2:]) else '')" $RUN/progress.jsonl 2>/dev/null)
    if [ -n "$TL" ]; then touch $RUN/STOP_REQUEST; log "think line: $TL; touched $RUN/STOP_REQUEST"; fi
  fi
  if [ ! -s $RUN/phase_times_mfr1.txt ] && [ "$(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $((C0 + 1)) ]; then
    python3 $IMPL/scripts/phase_times.py $RUN $((C0 + 1)) > $RUN/phase_times_mfr1.tmp 2>&1 && mv $RUN/phase_times_mfr1.tmp $RUN/phase_times_mfr1.txt \
      && log "update $((C0 + 1)) (first of mfr1) phase times: $(tr '\n' ';' < $RUN/phase_times_mfr1.txt | cut -c1-900)"
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "b1_stage_9b.sh ended rc=$rc at step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)"
exit $rc
