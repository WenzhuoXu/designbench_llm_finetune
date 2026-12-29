#!/bin/bash
# run_diag2.sh CHAIN_STAGE_NAME (diag2_s1): body of the training stage diag2_t4_unpin_rl of the review of 12-29 (JOB1_SPEC_final.md 4.2, Round 8a). From run_diag1.sh of diag1_s2.
#   code     impl_diag2 = impl_diag1b + dopt_rl/{pool_diag2, adv_diag2, losses_diag2, trainer_diag2}.py, configs/b1_9b_diag2_t4_unpin.yaml, scripts/{diag2_stage_9b.sh, phase_times_diag2.py,
#            check_pool_diag2.py}; MD5SUMS
#   harness  harness_rs1le and T1pub stack lab27/t1we/stack, as diag1 (T1pub rows here are anchors only)
#   data     SPEC.env: T4_POOLS (T4 starts), pool_pkb1 (T3 and T1pub anchors), mfr1_prep/anchor_t2pub
#   start    START.env: merged_fcr1g17, fresh LoRA r64 / a128
#   run dir  dopt_b1_9b/diag2_t4_unpin_rl; checkpoints of updates 10, 20, 30, 40 in kept; Drive orchard/project/dopt_b1_9b/diag2_t4_unpin_rl
#   stop     40 updates, think stop (.15 on two updates in a row), or STOP_REQUEST in the run dir
# Exit codes: 0 done or aborted (ABORTED in the run dir and a line in the chain LOG.txt); 75 chain USR1 (resumable).
set -uo pipefail
ARM=diag2_t4_unpin_rl; ME=${1:?stage name}; CFG=b1_9b_diag2_t4_unpin
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
P=$R9/rs1_prep
PK=$R9/pkb1_prep
X=${DIAG2_WALK_X:-$R9/diag2_s1}
IMPL=$R9/impl_diag2
HARN=$R9/harness_rs1le
POOL=$R9/pool_pkb1
RUN=${DIAG2_WALK_RUN:-$R9/$ARM}
KIT=$R9/t4d1_prep/kit
SITE=$R9/t4d1_prep/site
KIT3=$PK/kit_t3
T1C=$R9/lab27/t1we
D1=$R9/cbd1_s1
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $RUN/ABORTED
          [ -n "${DIAG2_WALK_RUN:-}" ] || echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; $ARM/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || abort "$UB missing"
. $UB
ub_guard $ME
[ -f $RUN/DONE ] && { log "$RUN/DONE exists: nothing to do"; exit 0; }
source $X/SPEC.env
: "${T2A_SHA1:?}" "${T3A_SHA1:?}" "${T4_POOLS:?}" "${T4_SHA1S:?}" "${T4_WITNESS:?}" "${STOP_ID:?}" "${THINK_OPEN:?}" "${EOS_IDS:?}" "${FAMILIES:?}"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
[ -s $IMPL/scripts/diag2_stage_9b.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || abort "$IMPL lacks scripts/diag2_stage_9b.sh or fails its MD5SUMS"
Y=$IMPL/configs/$CFG.yaml
grep -q '^      loss_mode: dopt_diag1 ' $Y && grep -q '^    kl_loss_coef: 1.0 ' $Y && grep -q '^    n: 8 ' $Y \
  && grep -q '^    ppo_mini_batch_size: 64 ' $Y && grep -q '^  train_batch_size: 120 ' $Y && grep -q '^    bypass_mode: true ' $Y \
  && grep -q '^    external_lib: dopt_rl.losses_diag2 ' $Y && grep -q '^  save_freq: 1' $Y && grep -q '^    enable_sleep_mode: true' $Y \
  && grep -q '^      lr: 1.0e-5 ' $Y && grep -q '^    lora_rank: 64 ' $Y && grep -q '^    lora_alpha: 128 ' $Y \
  && grep -q "^      merge: false " $Y \
  && grep -q "^    beta_kl: 0.01 " $Y && grep -q "^    beta_anc: 0.0033333333333333335 " $Y && grep -q "^    u_bad: 0.10$" $Y && grep -q "^    keep: \[10, 20, 30, 40\]" $Y \
  || abort "$Y lacks dopt_diag1 / kl 1.0 / n 8 / mini-batch 64 / batch 120 / bypass true / losses_diag2 / save_freq 1 / sleep mode / lr 1e-5 / r64 a128 / lora.merge false / beta_kl .01 / beta_anc .01:3 / u_bad .10 / keep"
(cd $HARN && md5sum -c --quiet $X/HARNESS_RS1LE.md5) || abort "$HARN fails HARNESS_RS1LE.md5"
(cd $KIT && md5sum -c --quiet KIT.md5) || abort "$KIT fails KIT.md5"
(cd $KIT3 && md5sum -c --quiet KIT_T3.md5) || abort "$KIT3 fails KIT_T3.md5"
(cd $T1C && md5sum -c --quiet $X/STACK_t1we.md5) || abort "the T1pub stack fails STACK_t1we.md5"
(cd $D1/code && md5sum -c --quiet MD5SUMS_s1o2) || abort "beam_collect.py and its code fail cbd1_s1/code/MD5SUMS_s1o2"
T2A=$R9/mfr1_prep/anchor_t2pub/pool.jsonl; T3A=$POOL/pool.jsonl
[ "$(sha1sum < $T2A | cut -c1-40)" = "$T2A_SHA1" ] || abort "$T2A sha1 is not $T2A_SHA1"
[ "$(sha1sum < $T3A | cut -c1-40)" = "$T3A_SHA1" ] || abort "$T3A sha1 is not $T3A_SHA1"
i=0; for f in ${T4_POOLS//:/ }; do
  i=$((i + 1)); s=$(echo $T4_SHA1S | cut -d: -f$i)
  [ -n "$s" ] && [ "$(sha1sum < $f | cut -c1-40)" = "$s" ] || abort "$f sha1 is not $s"
done
grep -q '^from dopt_rl import t1s8_env ' $IMPL/dopt_rl/harness_worker.py && grep -q 'diag_level.record' $IMPL/dopt_rl/harness_worker.py || abort "$IMPL/dopt_rl/harness_worker.py lacks the T1s printout or the level record"
export DOPT_DIAG2_T4_POOLS=$T4_POOLS DOPT_DIAG2_T4_WITNESS=$T4_WITNESS DOPT_GPK_FIXED_PKB1=$T3A DOPT_SGO_T2PUB_ANCHORS=$T2A DOPT_SGO_T3_ANCHORS=$T3A
FPY=$W/dopt/solvers/bin/python_pinned
VPY=$W/envs/verl/bin/python
( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  export DOPT_SGO_BC_DIR=$D1/code DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_SITE=$SITE
  PYTHONNOUSERSITE=1 PYTHONPATH=$HARN:$IMPL $FPY -c "import dopt_rl.harness_worker, dopt_rl.sgo_value, dopt_rl.sgo_defer, beam_collect" \
  && PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$HARN:$IMPL $FPY -c "import dopt_rl.fin_worker" ) > /tmp/${ME}_imp_$$.log 2>&1 \
  || abort "harness worker / sgo_value / fin worker do not import under $FPY ($(grep -v Warning /tmp/${ME}_imp_$$.log | tail -1 | cut -c1-300))"
( DOPT_SGO_STOP_ID=$STOP_ID PYTHONPATH=$HARN:$IMPL $VPY -c "import dopt_rl.pool_diag2, dopt_rl.losses_diag2, dopt_rl.trainer_diag2, dopt_rl.agent_loop" ) > /tmp/${ME}_impt_$$.log 2>&1 \
  || abort "pool_diag2 / losses_diag2 / trainer_diag2 / agent_loop do not import under $VPY ($(grep -v Warning /tmp/${ME}_impt_$$.log | tail -1 | cut -c1-300))"
# gates 2 and 3: no held-out T4 board among the starts and the draws, no Flash state among the T1pub anchors
PYTHONNOUSERSITE=1 PYTHONPATH=$HARN:$IMPL $VPY $IMPL/scripts/check_pool_diag2.py $P/heldout/T4.jsonl 40 > $RUN/checks/pool_gates.json 2> $RUN/checks/pool_gates.err \
  || abort "pool gates failed ($(tail -c 300 $RUN/checks/pool_gates.json) $(tail -1 $RUN/checks/pool_gates.err | cut -c1-200))"
find $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache \( -name '*.lock' -o -name '*.spawned' \) -delete 2>/dev/null   # gpk1d: run markers of a stopped run
ST=$X/START.env
[ -s $ST ] || abort "$ST missing (start model)"
STSHA=$(cat $ST | sha1sum | cut -c1-40)
if [ -s $RUN/START_USED.sha1 ]; then
  [ "$(cat $RUN/START_USED.sha1)" = "$STSHA" ] || abort "$ST changed since the run's first start"
fi
unset START_MODEL START_NAME
source $ST
: "${START_MODEL:?START.env: START_MODEL unset}"
[ -s $START_MODEL/MERGE.json ] || abort "start weights $START_MODEL/MERGE.json missing"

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
log "pool: $(wc -l < $T3A) states, T4 starts from $T4_POOLS (witness $T4_WITNESS); anchors T2pub $(wc -l < $T2A)"
[ -n "${DIAG2_WALK_RUN:-}" ] && { log "walk: every check before the GPU wait passed (RUN $RUN)"; exit 0; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) still hold >= 5 GB after 10 min"
[ -s $RUN/START_USED.sha1 ] || { echo "$STSHA" > $RUN/START_USED.sha1.tmp && mv $RUN/START_USED.sha1.tmp $RUN/START_USED.sha1 && cp $ST $RUN/START_USED.env; }

SM_BAD=$RUN/checks/start_model_${SLURM_JOB_ID:-x}.failed; rm -f $SM_BAD
if [ -s $START_MODEL.SHA1SUMS ]; then
  ( cd $START_MODEL && sha1sum -c --quiet $START_MODEL.SHA1SUMS > $RUN/checks/start_model_${SLURM_JOB_ID:-x}.log 2>&1 || touch $SM_BAD ) &
fi
ck() { cat $RUN/ckpt_t4/latest_checkpointed_iteration.txt 2>/dev/null || echo 0; }
C0=$(ck);
log "start: run $RUN, impl $IMPL, start '${START_NAME:-?}' $START_MODEL + fresh adapter, resume from step $C0"
export DOPT_B1_9B_MODEL=$START_MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL DOPT_B1_9B_HARNESS=$HARN
export DOPT_B1_9B_FAMILIES="$FAMILIES" DOPT_B1_9B_CONFIG_NAME=$CFG
export DOPT_B1_9B_T1PUB_STACK=$T1C/stack
export DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_CACHE=$RUN/fin_cache DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$SITE
export DOPT_PKB1_T3_KIT=$KIT3 DOPT_PKB1_T3_FIN_CACHE=$RUN/fin_cache_t3 DOPT_PKB1_QUOTAS=""
export DOPT_SGO_STOP_ID=$STOP_ID DOPT_SGO_EOS_IDS=$EOS_IDS DOPT_SGO_BC_DIR=$D1/code
unset DOPT_SGO_TEACHER_TOK DOPT_SGO_TEACHER_URLS DOPT_SGO_TEACHER_MODEL
setsid bash $IMPL/scripts/diag2_stage_9b.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping at step $(ck) (resumable from the last checkpoint)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $SM_BAD ]; then log "start model fails its SHA1SUMS"; stop_ep; abort "$START_MODEL fails $START_MODEL.SHA1SUMS"; fi
  if [ ! -s $RUN/phase_times_diag2.txt ] && [ "$(ck)" -ge $((C0 + 1)) ]; then
    python3 $IMPL/scripts/phase_times_diag2.py $RUN $START_MODEL $((C0 + 1)) > $RUN/phase_times_diag2.tmp 2>&1 && mv $RUN/phase_times_diag2.tmp $RUN/phase_times_diag2.txt \
      && log "update $((C0 + 1)) (first of this start) phase times against the hardware floor: $(tr '\n' ';' < $RUN/phase_times_diag2.txt | cut -c1-1500)"
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "diag2_stage_9b.sh ended rc=$rc at step $(ck)"
[ $rc -eq 0 ] || [ $rc -eq 75 ] || abort "diag2_stage_9b.sh rc=$rc ($(tail -3 $RUN/LOG.txt 2>/dev/null | tr '\n' ' ' | cut -c1-400))"
exit $rc
