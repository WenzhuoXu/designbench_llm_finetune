#!/bin/bash
# run_gst18.sh (gst18_s): body of chain stage 98zz_xgst18_9b (path stage 18, 12-29; STAGE18_ORDER.md). Built from stage 17's body run_98zx_tlc17b.sh.
#   code     /impl_gst18 (= impl_gst18 + dopt_rl/{gst_level, t1s8_env, pool_gst18, trainer_gst18}.py, configs/b1_9b_gst18.yaml, scripts/{gst_stage_9b.sh,
#            window_gst18.py, phase_times_gst.py}; MD5SUMS)
#   harness  harness_t1opw (Part A); T1pub solver stack lab27/t1ope/stack (t1opw + the stored settling error)
#   data     pool_gst18 (T1pub design 0 and improve anchors on the t1op interface; T3, T4 anchors), gen_gst18 (generated starts), pool_t1s8,
#            mfr1_prep/anchor_t2pub
#   start    START.env: START_MODEL (KL reference of every family) and, when set, START_LORA = an adapter that continues on it; else a fresh LoRA r64 / a128
#   run dir  /gst18 (adapter, AdamW state and slot table every update; Drive orchard/project/dopt_b1_9b/gst18)
#   stop     progress rule (mode gpg_gst18, design-0 T1pub chains, window from the series itself), think stop (.15 on two updates in a row), or
#            gst18/STOP_REQUEST
# Phase times of update 1 against the hardware floor: gst18/phase_times_gst18.txt and this log.
# Exit codes: 0 done or aborted (gst18/ABORTED and a line in the chain LOG.txt); 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
P=$R9/rs1_prep
PK=$R9/pkb1_prep
X=${GST18_WALK_X:-$R9/gst18_s}
IMPL=$R9/impl_gst18
HARN=$R9/harness_t1opw
POOL=${GST18_WALK_POOL:-$R9/pool_gst18}
T1SP=${GST18_WALK_T1S:-$R9/pool_t1s8}
GEN=${GST18_WALK_GEN:-$R9/gen_gst18}
RUN=${GST18_WALK_RUN:-$R9/gst18}
KIT=$R9/t4d1_prep/kit
SITE=$R9/t4d1_prep/site
KIT3=$PK/kit_t3
T1C=$R9/lab27/t1ope
D1=$R9/cbd1_s1
ME=98zz_xgst18_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $RUN/ABORTED
          [ -n "${GST18_WALK_RUN:-}" ] || echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; gst18/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || abort "$UB missing"
. $UB
ub_guard $ME
[ -f $RUN/DONE ] && { log "$RUN/DONE exists: nothing to do"; exit 0; }
source $X/SPEC.env
: "${T2A_SHA1:?}" "${T3A_SHA1:?}" "${STOP_ID:?}" "${THINK_OPEN:?}" "${EOS_IDS:?}" "${FAMILIES:?}"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
[ -s $IMPL/scripts/gst_stage_9b.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || abort "$IMPL lacks scripts/gst_stage_9b.sh or fails its MD5SUMS"
Y=$IMPL/configs/b1_9b_gst18.yaml
grep -q '^      loss_mode: dopt_mpr1 ' $Y && grep -q '^    kl_loss_coef: 1.0 ' $Y && grep -q '^    n: 8 ' $Y \
  && grep -q '^    ppo_mini_batch_size: 64 ' $Y && grep -q '^  train_batch_size: 120 ' $Y && grep -q '^    bypass_mode: true ' $Y \
  && grep -q '^    external_lib: dopt_rl.losses_mpr1 ' $Y && grep -q '^  save_freq: 1' $Y && grep -q '^    enable_sleep_mode: true' $Y \
  && grep -q '^      lr: 1.0e-5 ' $Y && grep -q '^    lora_rank: 64 ' $Y && grep -q '^    lora_alpha: 128 ' $Y \
  && grep -q '^    beta_anc: 0.05 ' $Y && grep -q "^      merge: false " $Y \
  || abort "$Y lacks dopt_mpr1 / kl 1.0 / n 8 / mini-batch 64 / batch 120 / bypass true / losses_mpr1 / save_freq 1 / sleep mode / lr 1e-5 / r64 a128 / beta_anc .05 / lora.merge false"
(cd $HARN && md5sum -c --quiet $X/HARNESS_T1OPW.md5) || abort "$HARN fails HARNESS_T1OPW.md5"
(cd $KIT && md5sum -c --quiet KIT.md5) || abort "$KIT fails KIT.md5"
(cd $KIT3 && md5sum -c --quiet KIT_T3.md5) || abort "$KIT3 fails KIT_T3.md5"
(cd $T1C && md5sum -c --quiet $X/STACK_t1ope.md5) || abort "the T1pub stack fails STACK_t1ope.md5"
(cd $D1/code && md5sum -c --quiet MD5SUMS_s1o2) || abort "beam_collect.py and its code fail cbd1_s1/code/MD5SUMS_s1o2"
T2A=$R9/mfr1_prep/anchor_t2pub/pool.jsonl; T3A=$POOL/pool.jsonl
[ "$(sha1sum < $T2A | cut -c1-40)" = "$T2A_SHA1" ] || abort "$T2A sha1 is not $T2A_SHA1"
[ "$(sha1sum < $T3A | cut -c1-40)" = "$T3A_SHA1" ] || abort "$T3A sha1 is not $T3A_SHA1"
[ -s $T1SP/POOL_SHA1.txt ] && (cd $T1SP && sha1sum -c --quiet POOL_SHA1.txt) || abort "$T1SP missing or fails its POOL_SHA1.txt"
for d in $POOL $GEN; do [ -s $d/POOL_SHA1.txt ] && (cd $d && sha1sum -c --quiet POOL_SHA1.txt) || abort "$d missing or fails its POOL_SHA1.txt"; done
grep -q '^from dopt_rl import t1s8_env ' $IMPL/dopt_rl/harness_worker.py && grep -q 'gst_level.record' $IMPL/dopt_rl/harness_worker.py || abort "$IMPL/dopt_rl/harness_worker.py lacks the T1s printout or the level record"
FPY=$W/dopt/solvers/bin/python_pinned
VPY=$W/envs/verl/bin/python
( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  export DOPT_SGO_BC_DIR=$D1/code DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_SITE=$SITE
  PYTHONNOUSERSITE=1 PYTHONPATH=$HARN:$IMPL $FPY -c "import dopt_rl.harness_worker, dopt_rl.sgo_value, dopt_rl.sgo_defer, beam_collect" \
  && PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$HARN:$IMPL $FPY -c "import dopt_rl.fin_worker" ) > /tmp/${ME}_imp_$$.log 2>&1 \
  || abort "harness worker / sgo_value / fin worker do not import under $FPY ($(grep -v Warning /tmp/${ME}_imp_$$.log | tail -1 | cut -c1-300))"
( DOPT_SGO_STOP_ID=$STOP_ID PYTHONPATH=$HARN:$IMPL $VPY -c "import dopt_rl.pool_gst18, dopt_rl.losses_mpr1, dopt_rl.trainer_gst18, dopt_rl.agent_loop_tlc17" ) > /tmp/${ME}_impt_$$.log 2>&1 \
  || abort "pool_gst18 / losses_mpr1 / trainer_gst18 / agent_loop do not import under $VPY ($(grep -v Warning /tmp/${ME}_impt_$$.log | tail -1 | cut -c1-300))"
find $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache \( -name '*.lock' -o -name '*.spawned' \) -delete 2>/dev/null   # gpk1d: run markers of a stopped run
ST=$X/START.env
[ -s $ST ] || abort "$ST missing (start model)"
STSHA=$(cat $ST | sha1sum | cut -c1-40)
if [ -s $RUN/START_USED.sha1 ]; then
  [ "$(cat $RUN/START_USED.sha1)" = "$STSHA" ] || abort "$ST changed since the run's first start"
fi
unset START_MODEL START_NAME START_LORA START_LORA_SHA1
source $ST
: "${START_MODEL:?START.env: START_MODEL unset}"
[ -s $START_MODEL/MERGE.json ] || abort "start weights $START_MODEL/MERGE.json missing"
if [ -n "${START_LORA:-}" ]; then
  [ "$(sha1sum < $START_LORA/adapter_model.safetensors | cut -c1-40)" = "${START_LORA_SHA1:?}" ] || abort "$START_LORA sha1 is not START_LORA_SHA1"
fi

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
log "pool: $(wc -l < $T3A) states, generated starts $(wc -l < $GEN/index.jsonl), T1s $(wc -l < $T1SP/pool.jsonl); anchors T2pub $(wc -l < $T2A)"
[ -n "${GST18_WALK_RUN:-}" ] && { log "walk: every check before the GPU wait passed (RUN $RUN)"; exit 0; }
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
ck() { cat $RUN/ckpt_gst/latest_checkpointed_iteration.txt 2>/dev/null || echo 0; }
C0=$(ck);
log "start: run $RUN, impl $IMPL, start '${START_NAME:-?}' $START_MODEL + ${START_LORA:-fresh adapter}, resume from step $C0"
export DOPT_B1_9B_MODEL=$START_MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL DOPT_B1_9B_HARNESS=$HARN
export DOPT_B1_9B_FAMILIES="$FAMILIES" DOPT_B1_9B_CONFIG_NAME=b1_9b_gst18
export DOPT_B1_9B_T1PUB_STACK=$T1C/stack
export DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_CACHE=$RUN/fin_cache DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$SITE
export DOPT_PKB1_T3_KIT=$KIT3 DOPT_PKB1_T3_FIN_CACHE=$RUN/fin_cache_t3 DOPT_PKB1_QUOTAS=""
export DOPT_SGO_STOP_ID=$STOP_ID DOPT_SGO_EOS_IDS=$EOS_IDS DOPT_SGO_BC_DIR=$D1/code
export DOPT_SGO_T2PUB_ANCHORS=$T2A DOPT_SGO_T3_ANCHORS=$T3A
export DOPT_TLC17_T1S_POOL=$T1SP DOPT_GST18_GEN=$GEN
unset DOPT_GST18_ADAPTER; [ -z "${START_LORA:-}" ] || export DOPT_GST18_ADAPTER=$START_LORA
export DOPT_GPK_FIXED_PKB1=$T3A

unset DOPT_SGO_TEACHER_TOK DOPT_SGO_TEACHER_URLS DOPT_SGO_TEACHER_MODEL
setsid bash $IMPL/scripts/gst_stage_9b.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping at step $(ck) (resumable from the last checkpoint)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $SM_BAD ]; then log "start model fails its SHA1SUMS"; stop_ep; abort "$START_MODEL fails $START_MODEL.SHA1SUMS"; fi
  if [ ! -s $RUN/phase_times_gst18.txt ] && [ "$(ck)" -ge $((C0 + 1)) ]; then
    python3 $IMPL/scripts/phase_times_gst.py $RUN $START_MODEL $((C0 + 1)) > $RUN/phase_times_gst18.tmp 2>&1 && mv $RUN/phase_times_gst18.tmp $RUN/phase_times_gst18.txt \
      && log "update $((C0 + 1)) (first of this start) phase times against the hardware floor: $(tr '\n' ';' < $RUN/phase_times_gst18.txt | cut -c1-1500)"
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "gst_stage_9b.sh ended rc=$rc at step $(ck)"
[ $rc -eq 0 ] || [ $rc -eq 75 ] || abort "gst_stage_9b.sh rc=$rc ($(tail -3 $RUN/LOG.txt 2>/dev/null | tr '\n' ' ' | cut -c1-400))"
exit $rc
