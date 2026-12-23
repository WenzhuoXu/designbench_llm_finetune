#!/bin/bash
# run_98z_gpk1.sh (gpk1_s11): body of chain stage 98zg4_gpk1i_9b = gpk1_s10 (run dir gpk1g, resumed at its newest checkpoint) with
# code impl_gpk1i (T4|improve bridge visits carry a stored 9B-written chain, STAGE14_T4I_GEMINI.md with the coordinator's gate) and
# pool $R9/pool_gpk1i (gpk1_bcode5/chain_pool.py). At the first start it moves the stop files of the switch and any rollout cache of
# an unfinished step aside, and copies the chain build's finishes into the run's cache. At every start it recomputes the T4 bridge
# slots (t4_split.py). Progress windows count from the switch (mode gpg_gpk1i). Text of gpk1_s10 follows.
# run_98z_gpk1.sh (gpk1_s10): body of chain stage 98zg1_gpk1h_9b = gpk1_s9 (run dir gpk1g, resumed) with code impl_gpk1h =
# impl_gpk1g + dopt_rl/t1tree.py (T1pub operator runs: node slots shared by remaining solves, likeliest solves first; same
# pass, same result, same cache). For the job boundary 193954 -> 194452 (coordinator 12-23). Text of gpk1_s9 follows.
# run_98z_gpk1.sh (gpk1_s9): body of chain stage 98zh_gpk1g_9b = gpk1_s8 with code impl_gpk1g (coordinator 12-23, "use pkb1's
# own utilities"): trained returns G, D in pkb1's basin utilities (T4 -ln(F + o_board), T1pub F / s, s_table_gpk1g.json),
# a group with a utility value error left out whole, pkb1's per-cell scale and clip in place of the RMS sigma. New run dir
# gpk1g from merged_fcr1g17 at step 0, fresh scale state; the run caches are also seeded once from gpk1c2's fin / op1p caches
# (keyed by design, raw O and F). Everything else as gpk1_s8.
# Earlier text of the gpk1 body follows (paths below are the ones used).
# coordinator gate, amendments 1-10). Built from sgo1L_s/run_98x_sgo1L.sh without the teacher.
#   code     $R9/impl_gpk1 (= impl_sgo1L2 + dopt_rl/{trainer_gpk1, pool_gpk1}.py, dopt_rl/{agent_loop, harness_worker,
#            sgo_value}.py (gpk1 paragraphs), configs/b1_9b_gpk1.yaml, scripts/{gpk_stage_9b.sh, phase_times_gpk.py};
#            impl_gpk1/MD5SUMS)
#   pool     $R9/pool_gpk1 (frozen here once from gpk1_build/bridge after its DONE): pool.jsonl = bridges.jsonl (bridge
#            starts with their admitted guided traces), fixed_27b.jsonl (the held-aside 20 % of admitted 27B states); fixed
#            pool_pkb1/pool.jsonl (T4 / T1pub entries); anchors mfr1_prep/anchor_t2pub/pool.jsonl (T2pub) and
#            pool_pkb1/pool.jsonl (T3 entries); sha1s in $RUN/POOL_SHA1.txt
#   start    merged_fcr1g17 (START.env) with a fresh LoRA r64 / a128 and optimiser = pi_ref
#   run dir  $R9/gpk1 (checkpoint every update; Drive orchard/project/dopt_b1_9b/gpk1, the last checkpoint copied once more
#            when the trainer ends)
#   stop     progress rule (W 6, mode gpg_gpk1), think stop (pooled think_budget > .15 on two updates in a row), or a
#            hand-made gpk1/STOP_REQUEST; the result is the last checkpoint before the stop.
# Phase times of update 1 against the hardware floor: gpk1/phase_times_gpk1.txt and this log (project rule 8).
# Exit codes: 0 done or aborted (gpk1/ABORTED and a line in the chain LOG.txt: an abort is never only an exit 0);
# 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
P=$R9/rs1_prep
PK=$R9/pkb1_prep
X=${GPK1_WALK_X:-$R9/gpk1_s11}
IMPL=$R9/impl_gpk1i
HARN=$R9/harness_rs1
BR=$R9/gpk1_build/bridge4                  # final form (bridge_gen4 / bridge_select4)
POOL=$R9/pool_gpk1i
CB=$R9/gpk1_build/chain1
RUN=${GPK1_WALK_RUN:-$R9/gpk1g}
KIT=$R9/t4d1_prep/kit
SITE=$R9/t4d1_prep/site
KIT3=$PK/kit_t3
T1C=$R9/lab27/t1c
D1=$R9/cbd1_s1
ME=98zg4_gpk1i_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $RUN/ABORTED
          [ -n "${GPK1_WALK_RUN:-}" ] || echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; gpk1g/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || abort "$UB missing"
. $UB
ub_guard $ME
if [ -f $RUN/STOP_REQUEST ] && grep -q "^gpk1d switch" $RUN/STOP_REQUEST; then   # the gpk1c2 -> gpk1d switch after update 1
  [ -f $RUN/DONE ] && mv $RUN/DONE $RUN/DONE_gpk1d_switch
  mv $RUN/STOP_REQUEST $RUN/STOP_REQUEST_gpk1d_switch
  log "gpk1d switch: DONE and STOP_REQUEST of the stop after update 1 moved aside (*_gpk1d_switch); resuming with $IMPL"
fi
if [ -f $RUN/STOP_REQUEST ] && grep -q "^gpk1i switch" $RUN/STOP_REQUEST; then   # the switch to the chain pool
  [ -f $RUN/DONE ] && mv $RUN/DONE $RUN/DONE_gpk1i_switch
  mv $RUN/STOP_REQUEST $RUN/STOP_REQUEST_gpk1i_switch
  log "gpk1i switch: DONE and STOP_REQUEST moved aside (*_gpk1i_switch); resuming with $IMPL"
fi
[ -f $RUN/DONE ] && { log "$RUN/DONE exists: nothing to do"; exit 0; }
source $X/SPEC.env
: "${T2A_SHA1:?}" "${T3A_SHA1:?}" "${STOP_ID:?}" "${THINK_OPEN:?}" "${EOS_IDS:?}" "${FAMILIES:?}"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
[ -s $IMPL/scripts/gpk_stage_9b.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || abort "$IMPL lacks scripts/gpk_stage_9b.sh or fails its MD5SUMS"
Y=$IMPL/configs/b1_9b_gpk1.yaml
grep -q '^      loss_mode: dopt_sgo ' $Y && grep -q '^    kl_loss_coef: 1.0 ' $Y && grep -q '^    n: 8 ' $Y \
  && grep -q '^    ppo_mini_batch_size: 80 ' $Y && grep -q '^  train_batch_size: 96 ' $Y && grep -q '^    bypass_mode: false ' $Y \
  && grep -q '^    external_lib: dopt_rl.losses_sgo ' $Y && grep -q '^  save_freq: 1' $Y && grep -q '^    enable_sleep_mode: true' $Y \
  && grep -q '^      lr: 1.0e-5 ' $Y && grep -q '^    lora_rank: 64 ' $Y && grep -q '^    lora_alpha: 128 ' $Y \
  && grep -q '^    beta_anc: 0.05 ' $Y \
  || abort "$Y lacks dopt_sgo / kl 1.0 / n 8 / mini-batch 80 / batch 96 / bypass false / losses_sgo / save_freq 1 / sleep mode / lr 1e-5 / r64 a128 / beta_anc .05"
(cd $HARN && md5sum -c --quiet $P/HARNESS_RS1.md5) || abort "$HARN fails rs1_prep/HARNESS_RS1.md5"
(cd $KIT && md5sum -c --quiet KIT.md5) || abort "$KIT fails KIT.md5"
(cd $KIT3 && md5sum -c --quiet KIT_T3.md5) || abort "$KIT3 fails KIT_T3.md5"
(cd $T1C && md5sum -c --quiet $P/T1PUB_STACK.md5) || abort "the T1pub stack fails $P/T1PUB_STACK.md5"
(cd $D1/code && md5sum -c --quiet MD5SUMS_s1o2) || abort "beam_collect.py and its code fail cbd1_s1/code/MD5SUMS_s1o2"
T2A=$R9/mfr1_prep/anchor_t2pub/pool.jsonl; T3A=$R9/pool_pkb1/pool.jsonl
[ "$(sha1sum < $T2A | cut -c1-40)" = "$T2A_SHA1" ] || abort "$T2A sha1 is not $T2A_SHA1"
[ "$(sha1sum < $T3A | cut -c1-40)" = "$T3A_SHA1" ] || abort "$T3A sha1 is not $T3A_SHA1"
# the pool: frozen once from the bridge stage's output
if [ ! -s $POOL/POOL_SHA1.txt ]; then
  abort "$POOL missing: the chain build (98zg2_t4ichain_9b) has not finished"
fi
(cd $POOL && sha1sum -c --quiet POOL_SHA1.txt) || abort "$POOL fails its POOL_SHA1.txt"
[ "$( (cd $POOL && cat chains/*.json | sha1sum; cat states/*.jsonl | sha1sum) )" = "$(cat $POOL/CHAINS_SHA1.txt)" ] || abort "$POOL chains/ or states/ fail CHAINS_SHA1.txt"
FPY=$W/dopt/solvers/bin/python_pinned
VPY=$W/envs/verl/bin/python
( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  export DOPT_SGO_BC_DIR=$D1/code DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_SITE=$SITE
  PYTHONNOUSERSITE=1 PYTHONPATH=$HARN:$IMPL $FPY -c "import dopt_rl.harness_worker, dopt_rl.sgo_value, dopt_rl.sgo_defer, beam_collect" \
  && PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$HARN:$IMPL $FPY -c "import dopt_rl.fin_worker" ) > /tmp/${ME}_imp_$$.log 2>&1 \
  || abort "harness worker / sgo_value / fin worker do not import under $FPY ($(grep -v Warning /tmp/${ME}_imp_$$.log | tail -1 | cut -c1-300))"
( DOPT_SGO_STOP_ID=$STOP_ID PYTHONPATH=$HARN:$IMPL $VPY -c "import dopt_rl.pool_gpk1, dopt_rl.losses_sgo, dopt_rl.sgo_forecast, dopt_rl.trainer_gpk1, dopt_rl.agent_loop" ) > /tmp/${ME}_impt_$$.log 2>&1 \
  || abort "pool_gpk1 / losses_sgo / trainer_gpk1 / agent_loop do not import under $VPY ($(grep -v Warning /tmp/${ME}_impt_$$.log | tail -1 | cut -c1-300))"
find $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache \( -name '*.lock' -o -name '*.spawned' \) -delete 2>/dev/null   # gpk1d: run markers of a stopped run
ST=$X/START.env
[ -s $ST ] || abort "$ST missing (merged_fcr1g17)"
STSHA=$(sha1sum < $ST | cut -c1-40)
if [ -s $RUN/START_USED.sha1 ]; then
  [ "$(cat $RUN/START_USED.sha1)" = "$STSHA" ] || abort "$ST changed since the run's first start"
fi
unset START_MODEL START_NAME
source $ST
: "${START_MODEL:?START.env: START_MODEL unset}"
[ -s $START_MODEL/MERGE.json ] || abort "start weights $START_MODEL/MERGE.json missing"
grep -qx "MODEL=$START_MODEL" $CB/MODEL_USED.txt 2>/dev/null || abort "chains were not generated with $START_MODEL ($CB/MODEL_USED.txt)"
# the start's own weights generated the bridges (amendment 9)
grep -qx "MODEL=$START_MODEL" $BR/MODEL_USED.txt 2>/dev/null || abort "bridges were not generated with $START_MODEL ($BR/MODEL_USED.txt)"
$VPY - "$START_MODEL" "$STOP_ID" "$THINK_OPEN" "$EOS_IDS" > $RUN/checks/token_ids.txt 2>&1 <<'PY' || abort "token ids of SPEC.env do not match the tokenizer ($(tail -1 $RUN/checks/token_ids.txt | cut -c1-300))"
import sys
from transformers import AutoTokenizer
s = AutoTokenizer.from_pretrained(sys.argv[1])
stop, to, eos = int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")], [int(x) for x in sys.argv[4].split(",")]
assert s.convert_tokens_to_ids("</think>") == stop, ("</think>", s.convert_tokens_to_ids("</think>"), stop)
assert s.encode("<think>\n", add_special_tokens=False) == to, ("<think>\\n", s.encode("<think>\n", add_special_tokens=False), to)
assert s.convert_tokens_to_ids("<|im_end|>") in eos, ("<|im_end|>", eos)
print("token ids ok:", stop, to, eos)
PY
for p in "$IMPL" "$HARN" "$POOL" "$RUN" "$START_MODEL"; do
  case "$(realpath -m "$p")/" in $W/dopt_b1/*) abort "$p is inside the 27B run's $W/dopt_b1" ;; esac
done
log "pool: bridges $(wc -l < $POOL/pool.jsonl), fixed 27B $(wc -l < $POOL/fixed_27b.jsonl), pkb1 $(wc -l < $T3A); anchors T2pub $(wc -l < $T2A)"
[ -n "${GPK1_WALK_RUN:-}" ] && { log "walk: every check before the GPU wait passed (RUN $RUN)"; exit 0; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) still hold >= 5 GB after 10 min"
[ -s $RUN/START_USED.sha1 ] || { echo "$STSHA" > $RUN/START_USED.sha1.tmp && mv $RUN/START_USED.sha1.tmp $RUN/START_USED.sha1 && cp $ST $RUN/START_USED.env; }
# caches of the turn extraction and the sgo1 pool build (finishes, one-pass values; keyed by design) seed the run's caches once
if [ ! -e $RUN/.caches_seeded ]; then
  for SC in ${SEED_CACHES:-}; do
    [ -d $SC ] || continue
    cp -rn $SC/fin_t4/. $RUN/fin_cache/ 2>/dev/null; cp -rn $SC/op1p/. $RUN/op1p_cache/ 2>/dev/null
  done
  for d in fin_cache op1p_cache; do [ -d $R9/gpk1c2/$d ] && cp -rn $R9/gpk1c2/$d/. $RUN/$d/ 2>/dev/null; done   # gpk1g: raw O / F, keyed by design
  find $RUN/fin_cache $RUN/op1p_cache \( -name '*.lock' -o -name '*.spawned' \) -delete 2>/dev/null
  touch $RUN/.caches_seeded; log "run caches seeded from ${SEED_CACHES:-none} and gpk1c2: fin $(find $RUN/fin_cache -type f | wc -l), op1p $(find $RUN/op1p_cache -type f | wc -l)"
fi
if [ ! -e $RUN/.gpk1i_seeded ]; then   # once: finishes of the chain build; a rollout cached under the old pool is not replayed
  cp -rn $CB/cache/fin_t4/. $RUN/fin_cache/ 2>/dev/null
  find $RUN/fin_cache \( -name '*.lock' -o -name '*.spawned' \) -delete 2>/dev/null
  mkdir -p $RUN/rollout_cache_gpk1h; mv $RUN/rollout_cache/*.pt $RUN/rollout_cache_gpk1h/ 2>/dev/null
  touch $RUN/.gpk1i_seeded; log "first start on the chain pool: fin cache $(find $RUN/fin_cache -type f | wc -l) files, old rollout cache moved to rollout_cache_gpk1h"
fi
SM_BAD=$RUN/checks/start_model_${SLURM_JOB_ID:-x}.failed; rm -f $SM_BAD
if [ -s $START_MODEL.SHA1SUMS ]; then
  ( cd $START_MODEL && sha1sum -c --quiet $START_MODEL.SHA1SUMS > $RUN/checks/start_model_${SLURM_JOB_ID:-x}.log 2>&1 || touch $SM_BAD ) &
fi
ck() { cat $RUN/ckpt_gpk/latest_checkpointed_iteration.txt 2>/dev/null || echo 0; }
C0=$(ck)
log "start: run $RUN, impl $IMPL, start '${START_NAME:-?}' $START_MODEL, resume from step $C0"
export DOPT_B1_9B_MODEL=$START_MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL DOPT_B1_9B_HARNESS=$HARN
export DOPT_B1_9B_FAMILIES="$FAMILIES" DOPT_B1_9B_CONFIG_NAME=b1_9b_gpk1
export DOPT_B1_9B_T1PUB_STACK=$T1C/stack
export DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_CACHE=$RUN/fin_cache DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$SITE
export DOPT_PKB1_T3_KIT=$KIT3 DOPT_PKB1_T3_FIN_CACHE=$RUN/fin_cache_t3 DOPT_PKB1_QUOTAS=""
export DOPT_SGO_STOP_ID=$STOP_ID DOPT_SGO_EOS_IDS=$EOS_IDS DOPT_SGO_BC_DIR=$D1/code
export DOPT_SGO_T2PUB_ANCHORS=$T2A DOPT_SGO_T3_ANCHORS=$T3A
export DOPT_GPK_REFLP=$POOL DOPT_GPK_BRIDGES=$POOL/pool.jsonl DOPT_GPK_FIXED_PKB1=$T3A DOPT_GPK_FIXED_27B=$POOL/fixed_27b.jsonl
export DOPT_GPK_T4_SPLIT=$(python3 $X/t4_split.py $RUN 20 2>> $RUN/t4_split.log)
[ -n "$DOPT_GPK_T4_SPLIT" ] || abort "t4_split.py gave no split ($(tail -1 $RUN/t4_split.log | cut -c1-300))"
log "T4 bridge slots improve,repair = $DOPT_GPK_T4_SPLIT ($(tail -1 $RUN/t4_split.log))"
unset DOPT_SGO_TEACHER_TOK DOPT_SGO_TEACHER_URLS DOPT_SGO_TEACHER_MODEL
setsid bash $IMPL/scripts/gpk_stage_9b.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping at step $(ck) (resumable from the last checkpoint)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $SM_BAD ]; then log "start model fails its SHA1SUMS"; stop_ep; abort "$START_MODEL fails $START_MODEL.SHA1SUMS"; fi
  if [ ! -s $RUN/phase_times_gpk1.txt ] && [ "$(ck)" -ge $((C0 + 1)) ]; then
    python3 $IMPL/scripts/phase_times_gpk.py $RUN $START_MODEL $((C0 + 1)) > $RUN/phase_times_gpk1.tmp 2>&1 && mv $RUN/phase_times_gpk1.tmp $RUN/phase_times_gpk1.txt \
      && log "update $((C0 + 1)) (first of this start) phase times against the hardware floor: $(tr '\n' ';' < $RUN/phase_times_gpk1.txt | cut -c1-1500)"
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "gpk_stage_9b.sh ended rc=$rc at step $(ck)"
[ $rc -eq 0 ] || [ $rc -eq 75 ] || abort "gpk_stage_9b.sh rc=$rc ($(tail -3 $RUN/LOG.txt 2>/dev/null | tr '\n' ' ' | cut -c1-400))"
exit $rc
