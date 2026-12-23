#!/bin/bash
# run_98x_sgo1L2.sh: body of chain stage 98x3_sgo1L0_9b (coordinator 12-23 00:30) = the sgo1L run (run dir $R9/sgo1L) resumed
# from its last checkpoint with code $R9/impl_sgo1L2 = impl_sgo1L with dopt_rl/trainer_sgo.py replaced: while the deferred
# value files arrive, the rollout cache, the 27B pass on every j = 0 target row without a budget turn, and the old-logp and
# reference passes of the kept rows run (they do not read the values); method, rows, oracle and order unchanged. The entry
# sorts before 98x3_sgo1L_9b, so the chain's next start of the stage (job limit) runs it; 98x3_sgo1L_9b then finds
# sgo1L/DONE and exits. Phase times of its first update: sgo1L/phase_times_L2.txt. The sgo1L header follows:
# run_98x_sgo1L.sh: body of chain stage 98x3_sgo1L_9b = path stage 13, sgo1L = sgo1 with the length repair (coordinator
# 12-22 23:2x; analysis/training_path_20261215/STAGE13_LENGTH_GEMINI.md with its coordinator gate), run dir $R9/sgo1L, code
# $R9/impl_sgo1L (= impl_sgo1b with dopt_rl/{harness_worker, trainer_sgo}.py replaced and dopt_rl/sgo_len.py added):
#   sgo1b  T1pub basin operator runs in their own processes, no L_20 searches; the think stop is one pooled rate over all
#          replies (target turns + anchor replies), > .15 on two updates in a row;
#   A      a conciseness sentence at the end of the system message of the 27B's render x_T only (the student's prompt is
#          unchanged);
#   B      the 6,400 -> 8,000 ramp leaves u_i (discrete penalties stay); a sibling-centred length term on the think tokens
#          of j = 0 target rows above z_0 = 4,000, weight lambda_k from a PI rule on the update's pooled budget rate;
#   C      think Delta of rows without bad_0 centred by its family mean over the scored tokens of the update.
# Start (SEED.env: --step 0, needs sgo1/DONE): merged_fcr1g17 with a fresh LoRA and optimiser, lambda state 0 (saved with
# each checkpoint, global_step_k/sgo_lambda.json, so a resume keeps it). Everything else as run_98x_sgo1.sh (its header):
# run_98x_sgo1.sh: body of chain stage 98x2_sgo1_9b = path stage 13, sgo1 (coordinator 12-22; STAGE13_GEMINI_v2.md with the
# coordinator gate, amendments 1-10). Built from cbd1_prep/run_98v5e_cbd1.sh.
#   code     $R9/impl_sgo1 (= impl_mfr1 + dopt_rl/{trainer_sgo, losses_sgo, pool_sgo, teacher_worker, sgo_value,
#            sgo_forecast}.py, dopt_rl/{agent_loop, harness_worker}.py (sgo1 paragraphs), configs/b1_9b_sgo1.yaml,
#            scripts/{sgo_stage_9b.sh, phase_times_sgo.py}; impl_sgo1/MD5SUMS)
#   pool     $R9/pool_sgo1/pool.jsonl (sgo1_prep/build_sgo_pools.py on the stored 27B windows; sha1 in SPEC.env); anchors
#            mfr1_prep/anchor_t2pub/pool.jsonl (T2pub) and pool_pkb1/pool.jsonl (T3 entries)
#   teacher  base Qwen3.8-27B, node-local copy /tmp/cbd1_s1_27b of cbd1_s1's verified snapshot (made here when missing)
#   run dir  $R9/sgo1 (fresh LoRA r64 / a128 on merged_fcr1g17 = pi_ref; checkpoint every update; Drive
#            orchard/project/dopt_b1_9b/sgo1, the last checkpoint copied once more when the trainer ends)
#   stop     progress rule (W 16, mode gpg_sgo1), think stop (think_budget > .15 on two updates in a row), or a hand-made
#            sgo1/STOP_REQUEST; the result is the last checkpoint before the stop (amendment 9).
# Phase times of update 1 against the hardware floor: sgo1/phase_times_L2.txt and this log.
# Exit codes: 0 done or aborted (sgo1/ABORTED and a line in the chain LOG.txt: an abort is never only an exit 0);
# 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
P=$R9/rs1_prep
PK=$R9/pkb1_prep
X=${SGO1_WALK_X:-$R9/sgo1L2_s}
IMPL=$R9/impl_sgo1L2
HARN=$R9/harness_rs1
POOL=$R9/pool_sgo1
RUN=${SGO1_WALK_RUN:-$R9/sgo1L}
KIT=$R9/t4d1_prep/kit
SITE=$R9/t4d1_prep/site
KIT3=$PK/kit_t3
T1C=$R9/lab27/t1c
D1=$R9/cbd1_s1
ME=98x3_sgo1L0_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $RUN/ABORTED
          [ -n "${SGO1_WALK_RUN:-}" ] || echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; sgo1L/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || abort "$UB missing"
. $UB
ub_guard $ME
[ -f $RUN/DONE ] && { log "$RUN/DONE exists: nothing to do"; exit 0; }
source $X/SPEC.env
: "${POOL_SHA1:?}" "${T2A_SHA1:?}" "${T3A_SHA1:?}" "${STOP_ID:?}" "${THINK_OPEN:?}" "${EOS_IDS:?}" "${TEACHER_SNAP:?}" "${FAMILIES:?}"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
[ -s $IMPL/scripts/sgo_stage_9b.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) \
  || abort "$IMPL lacks scripts/sgo_stage_9b.sh or fails its MD5SUMS"
Y=$IMPL/configs/b1_9b_sgo1.yaml
grep -q '^      loss_mode: dopt_sgo ' $Y && grep -q '^    kl_loss_coef: 1.0 ' $Y && grep -q '^    n: 4 ' $Y \
  && grep -q '^    ppo_mini_batch_size: 56 ' $Y && grep -q '^  train_batch_size: 80 ' $Y && grep -q '^    bypass_mode: false ' $Y \
  && grep -q '^    external_lib: dopt_rl.losses_sgo ' $Y && grep -q '^  save_freq: 1' $Y && grep -q '^    enable_sleep_mode: true' $Y \
  && grep -q '^      lr: 1.0e-5 ' $Y && grep -q '^    lora_rank: 64 ' $Y && grep -q '^    lora_alpha: 128 ' $Y \
  || abort "$Y lacks dopt_sgo / kl 1.0 / n 4 / mini-batch 56 / batch 80 / bypass false / losses_sgo / save_freq 1 / sleep mode / lr 1e-5 / r64 a128"
(cd $HARN && md5sum -c --quiet $P/HARNESS_RS1.md5) || abort "$HARN fails rs1_prep/HARNESS_RS1.md5"
(cd $KIT && md5sum -c --quiet KIT.md5) || abort "$KIT fails KIT.md5"
(cd $KIT3 && md5sum -c --quiet KIT_T3.md5) || abort "$KIT3 fails KIT_T3.md5"
(cd $T1C && md5sum -c --quiet $P/T1PUB_STACK.md5) || abort "the T1pub stack fails $P/T1PUB_STACK.md5"
(cd $D1/code && md5sum -c --quiet MD5SUMS_s1o2) || abort "beam_collect.py and its code fail cbd1_s1/code/MD5SUMS_s1o2"
[ -s $POOL/pool.jsonl ] && [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] || abort "$POOL/pool.jsonl sha1 is not $POOL_SHA1"
T2A=$R9/mfr1_prep/anchor_t2pub/pool.jsonl; T3A=$R9/pool_pkb1/pool.jsonl
[ "$(sha1sum < $T2A | cut -c1-40)" = "$T2A_SHA1" ] || abort "$T2A sha1 is not $T2A_SHA1"
[ "$(sha1sum < $T3A | cut -c1-40)" = "$T3A_SHA1" ] || abort "$T3A sha1 is not $T3A_SHA1"
FPY=$W/dopt/solvers/bin/python_pinned
VPY=$W/envs/verl/bin/python
# solver side under the pinned solver Python: the harness worker (with sgo_value -> beam_collect) as sgo_stage_9b.sh starts
# it (PYTHONPATH $HARN:$IMPL) and the fin worker; trainer side under envs/verl: pool_sgo / losses_sgo / teacher_worker /
# trainer_sgo (PYTHONPATH $HARN:$IMPL, the '</think>' id set)
( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  export DOPT_SGO_BC_DIR=$D1/code DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_SITE=$SITE
  PYTHONNOUSERSITE=1 PYTHONPATH=$HARN:$IMPL $FPY -c "import dopt_rl.harness_worker, dopt_rl.sgo_value, dopt_rl.sgo_len, beam_collect" \
  && PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$HARN:$IMPL $FPY -c "import dopt_rl.fin_worker" ) > /tmp/${ME}_imp_$$.log 2>&1 \
  || abort "harness worker / sgo_value / fin worker do not import under $FPY ($(grep -v Warning /tmp/${ME}_imp_$$.log | tail -1 | cut -c1-300))"
( DOPT_SGO_STOP_ID=$STOP_ID PYTHONPATH=$HARN:$IMPL $VPY -c "import dopt_rl.pool_sgo, dopt_rl.losses_sgo, dopt_rl.sgo_len, dopt_rl.teacher_worker, dopt_rl.sgo_forecast, dopt_rl.trainer_sgo" ) > /tmp/${ME}_impt_$$.log 2>&1 \
  || abort "pool_sgo / losses_sgo / teacher_worker / trainer_sgo do not import under $VPY ($(grep -v Warning /tmp/${ME}_impt_$$.log | tail -1 | cut -c1-300))"
find $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache -name '*.lock' -delete 2>/dev/null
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
# the token ids of SPEC.env against both tokenizers (vocabulary, ids and merges identical; templates differ)
$VPY - "$START_MODEL" "$TEACHER_SNAP" "$STOP_ID" "$THINK_OPEN" "$EOS_IDS" > $RUN/checks/token_ids.txt 2>&1 <<'PY' || abort "token ids of SPEC.env do not match the tokenizers ($(tail -1 $RUN/checks/token_ids.txt | cut -c1-300))"
import sys
from transformers import AutoTokenizer
s, t = AutoTokenizer.from_pretrained(sys.argv[1]), AutoTokenizer.from_pretrained(sys.argv[2])
stop, to, eos = int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")], [int(x) for x in sys.argv[5].split(",")]
for k in (s, t):
    assert k.convert_tokens_to_ids("</think>") == stop, ("</think>", k.convert_tokens_to_ids("</think>"), stop)
    assert k.encode("<think>\n", add_special_tokens=False) == to, ("<think>\\n", k.encode("<think>\n", add_special_tokens=False), to)
    assert k.convert_tokens_to_ids("<|im_end|>") in eos, ("<|im_end|>", eos)
assert s.get_vocab() == t.get_vocab(), "vocabularies differ"
print("token ids ok:", stop, to, eos)
PY
for p in "$IMPL" "$HARN" "$POOL" "$RUN" "$START_MODEL"; do
  case "$(realpath -m "$p")/" in $W/dopt_b1/*) abort "$p is inside the 27B run's $W/dopt_b1" ;; esac
done
log "pool: $(wc -l < $POOL/pool.jsonl) states ($(python3 -c "import json,collections; c=collections.Counter(json.loads(l)['cell']+'|'+json.loads(l)['half'] for l in open('$POOL/pool.jsonl')); print(dict(sorted(c.items())))" | cut -c1-500)); anchors T2pub $(wc -l < $T2A) / T3 pool $(wc -l < $T3A)"
[ -n "${SGO1_WALK_RUN:-}" ] && { log "walk: every check before the teacher staging and the GPU wait passed (RUN $RUN)"; exit 0; }
# sgo1L2: continues the sgo1L run (seeded by 98x3_sgo1L_9b); it never seeds
[ -s $RUN/SEEDED.json ] || abort "$RUN/SEEDED.json missing: the sgo1L run was never seeded (stage 98x3_sgo1L_9b)"
# the teacher weights on this node (the collection's copy when present; verified as 98wf does)
LS=/tmp/cbd1_s1_27b
if [ ! -e $LS/.copied ]; then
  log "copying the teacher weights to $LS"
  rm -rf $LS.tmp && cp -rL $TEACHER_SNAP $LS.tmp || abort "weight copy to $LS failed"
  [ "$(cd $TEACHER_SNAP && find -L . -type f -printf '%P %s\n' | sort | md5sum)" = "$(cd $LS.tmp && find . -type f -printf '%P %s\n' | sort | md5sum)" ] \
    || abort "teacher weight copy size mismatch"
  touch $LS.tmp/.copied && rm -rf $LS && mv $LS.tmp $LS
fi
( [ -s $D1/logs/verify_27b.txt ] && ! grep -q '^BAD' $D1/logs/verify_27b.txt ) || abort "27B weights not verified (cbd1_s1/logs/verify_27b.txt)"
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) still hold >= 5 GB after 10 min"
[ -s $RUN/START_USED.sha1 ] || { echo "$STSHA" > $RUN/START_USED.sha1.tmp && mv $RUN/START_USED.sha1.tmp $RUN/START_USED.sha1 && cp $ST $RUN/START_USED.env; }
# caches of the pool build (finishes, one-pass values; keyed by design) seed the run's caches once
if [ ! -e $RUN/.caches_seeded ] && [ -d "${SEED_CACHE:-}" ]; then
  cp -rn $SEED_CACHE/fin_t4/. $RUN/fin_cache/ 2>/dev/null; cp -rn $SEED_CACHE/op1p/. $RUN/op1p_cache/ 2>/dev/null
  touch $RUN/.caches_seeded; log "run caches seeded from $SEED_CACHE: fin $(find $RUN/fin_cache -type f | wc -l), op1p $(find $RUN/op1p_cache -type f | wc -l)"
fi
SM_BAD=$RUN/checks/start_model_${SLURM_JOB_ID:-x}.failed; rm -f $SM_BAD
if [ -s $START_MODEL.SHA1SUMS ]; then
  ( cd $START_MODEL && sha1sum -c --quiet $START_MODEL.SHA1SUMS > $RUN/checks/start_model_${SLURM_JOB_ID:-x}.log 2>&1 || touch $SM_BAD ) &
fi
ck() { cat $RUN/ckpt_sgo/latest_checkpointed_iteration.txt 2>/dev/null || echo 0; }
C0=$(ck)
log "start: run $RUN, impl $IMPL, start '${START_NAME:-?}' $START_MODEL, teacher $LS, resume from step $C0"
export DOPT_B1_9B_MODEL=$START_MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL DOPT_B1_9B_HARNESS=$HARN
export DOPT_B1_9B_FAMILIES="$FAMILIES" DOPT_B1_9B_CONFIG_NAME=b1_9b_sgo1
export DOPT_B1_9B_T1PUB_STACK=$T1C/stack
export DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_CACHE=$RUN/fin_cache DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$SITE
export DOPT_PKB1_T3_KIT=$KIT3 DOPT_PKB1_T3_FIN_CACHE=$RUN/fin_cache_t3 DOPT_PKB1_QUOTAS=""
export DOPT_SGO_TEACHER_MODEL=$LS DOPT_SGO_TEACHER_TOK=$LS DOPT_SGO_STOP_ID=$STOP_ID DOPT_SGO_THINK_OPEN=$THINK_OPEN
export DOPT_SGO_EOS_IDS=$EOS_IDS DOPT_SGO_BC_DIR=$D1/code DOPT_SGO_T2PUB_ANCHORS=$T2A DOPT_SGO_T3_ANCHORS=$T3A
export DOPT_SGO_TOPK=5 DOPT_SGO_CONC=8
setsid bash $IMPL/scripts/sgo_stage_9b.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping at step $(ck) (resumable from the last checkpoint)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $SM_BAD ]; then log "start model fails its SHA1SUMS"; stop_ep; abort "$START_MODEL fails $START_MODEL.SHA1SUMS"; fi
  if [ ! -s $RUN/phase_times_L2.txt ] && [ "$(ck)" -ge $((C0 + 1)) ]; then
    python3 $IMPL/scripts/phase_times_sgo.py $RUN $START_MODEL $LS $((C0 + 1)) > $RUN/phase_times_L2.tmp 2>&1 && mv $RUN/phase_times_L2.tmp $RUN/phase_times_L2.txt \
      && log "update $((C0 + 1)) (first of this start) phase times against the hardware floor: $(tr '\n' ';' < $RUN/phase_times_L2.txt | cut -c1-1500)"
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "sgo_stage_9b.sh ended rc=$rc at step $(ck)"
[ $rc -eq 0 ] || [ $rc -eq 75 ] || abort "sgo_stage_9b.sh rc=$rc ($(tail -3 $RUN/LOG.txt 2>/dev/null | tr '\n' ' ' | cut -c1-400))"
exit $rc
