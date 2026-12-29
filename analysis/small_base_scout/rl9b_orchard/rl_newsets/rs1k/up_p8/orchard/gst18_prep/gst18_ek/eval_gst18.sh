#!/bin/bash
# eval_gst18.sh (path stage 18, 12-29): stage 14's eval_gpk1.sh with gst18 names. One held-out measurement of gst18's last checkpoint before
# its stop, served as a LoRA module on merged_fcr1g17 (12-24: no bf16 merge, as cs3 was measured): T1pub (4 circuits x K seeds, K = the number in $I5/T1PUB_SEEDS), T4, T3, T2pub (10 x 3 each, seeds 0-2), B 40 (rs1_prep/
# measure_orch_rs1.sh, harness_t1opw; T1pub on the t1op file and the stack t1opw). Readings (STAGE18_ORDER.md; gate A8): own target T1pub raw S_40 total against fcr1g17 with (a)
# and (b); T4 finished S_40, T2pub, T3 raw S_40 against fcr1g17; cs3 beside each; se over problems and over seeds; think at budget per family;
# the A8 decision in $EVD/tables/A8_gst18.json (a8_gst18.py). The product is $EVD/adapter_step<N> on START_MODEL; on
# acceptance a merged bf16 copy goes to $R9/merged_gst18g<N>_rounded for storage only (ROUNDED.txt).
# Exit codes: 0 measured; 3 inputs missing; 4 merge; 5 files changed; 7 an episode failed twice or a family did not finish (named in the chain LOG.txt; no readouts); 25 vLLM; 75 TERM (resumable).
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/rs1_prep; RUN=$R9/gst18; EVD=${GST18_EVAL:-$R9/gst18_eval}; I5=$R9/gst18_ek
T1PF=$R9/t1op_prep/heldout/T1pub_t1op.jsonl; T2PF=$R9/lab27/step5/data/T2pub_v1_heldout_lab.jsonl; T4P=$R9/t4d1_prep
BASE=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a; EV=$R9/rl9beval_orch/drc/rl9beval
NGPU=${NGPU:-4}; CONC=${CONC:-30}; MAX_SEQS=${MAX_SEQS:-64}
FAMS=${FAMS:-"T1pub T4 T3 T2pub"}
T1K=$(tr -dc 0-9 < $I5/T1PUB_SEEDS)      # T1pub seeds 0..T1K-1; all its episodes run at once, as the 30 of each other family do
PY=$WO/envs/kshot/bin/python
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/gst18_eval_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP; SPEC=$ORCH_TMP/start_plus_adapter
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
MS=$EVD/meas; MSS=$EVD/meas_start
mkdir -p $ORCH_TMP $EVD/logs $MS/logs
CHE=$WO/cache/home_r3b
[ -e $CHE/.seeded ] || { echo "ABORT: $CHE not seeded"; exit 2; }
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
LOG=$EVD/LOG.txt
log() { echo "$(date '+%F %T') [gst18 eval] $*" | tee -a $LOG; }
TERMD=0; trap 'TERMD=1' TERM; trap 'rm -rf $ORCH_TMP' EXIT
MEAS=$I5/measure_orch_gst18.sh    # rs1_prep/measure_orch_rs1.sh with SEEDS_<family> (episodes per problem of one family); also the checkpoint text of the episodes differs (adapter served, not merged)
J=${SLURM_JOB_ID:-$$}
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; $NGPU server(s), CONC $CONC per family (T1pub $((4 * T1K)): seeds 0-$((T1K - 1))), families $FAMS"
[ "${T1K:-0}" -ge 3 ] || { log "ABORT: $I5/T1PUB_SEEDS holds no seed count"; exit 3; }
[ -f $RUN/DONE ] || { log "ABORT: $RUN/DONE missing (gst18 has not stopped)"; exit 3; }
N=$(tr -dc 0-9 < $RUN/ckpt_gst/latest_checkpointed_iteration.txt 2>/dev/null)
[ -n "$N" ] && [ "$N" -ge 1 ] || { log "ABORT: no checkpoint in $RUN/ckpt_gst"; exit 3; }
[ -s $RUN/START_USED.env ] || { log "ABORT: $RUN/START_USED.env missing"; exit 3; }
[ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$(cat $MEAS.md5)" ] || { log "ABORT: $MEAS changed"; exit 5; }
(cd $P/heldout && md5sum -c --quiet $P/HELDOUT.md5) || { log "ABORT: $P/heldout fails $P/HELDOUT.md5"; exit 5; }
[ "$(md5sum < $T2PF | cut -d' ' -f1)" = d74694f2d9a4860b7d93d4d8d2d93956 ] || { log "ABORT: $T2PF changed"; exit 5; }
[ "$(sha256sum < $T1PF | cut -c1-8)" = a7b71f35 ] || { log "ABORT: $T1PF is not sha256 a7b71f35"; exit 5; }
(cd $R9/harness_t1opw && md5sum -c --quiet $I5/HARNESS_T1OPW.md5) || { log "ABORT: harness_t1opw fails HARNESS_T1OPW.md5"; exit 5; }
(cd $R9/lab27/t1opw && md5sum -c --quiet $I5/STACK_t1opw.md5) || { log "ABORT: the stack t1opw fails STACK_t1opw.md5"; exit 5; }
unset START_MODEL START_ADAPTER START_ADAPTER_SHA1 START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3 START_REF_T2pub T2PUB_REF_NAME
source $RUN/START_USED.env
source $I5/REFS_gst18.env      # the stored references; START_ADAPTER unset
: "${START_MODEL:?START_USED.env: START_MODEL unset}"
START_NAME=${START_NAME:-start}
REF_NAME=${REF_NAME:-$START_NAME}
ARM=gst18_qwen35_9b_g$N; SARM=gst18start_qwen35_9b
A=$RUN/ckpt_gst/global_step_$N/actor; AD=$EVD/adapter_step$N
FILES="model_world_size_4_rank_0.pt model_world_size_4_rank_1.pt model_world_size_4_rank_2.pt model_world_size_4_rank_3.pt lora_train_meta.json fsdp_config.json"
# families whose start-model episodes are measured here (no stored ones)
SFAMS=""
for F in $FAMS; do
  v="START_REF_$F"; d="${!v:-}"
  if [ -n "$d" ]; then
    [ "$(ls $d/*.jsonl 2>/dev/null | wc -l)" -ge 3 ] || { log "ABORT: $v=$d holds no episodes"; exit 3; }
  else SFAMS="${SFAMS:+$SFAMS }$F"; fi
done
log "gst18 step $N on start '$START_NAME' ($START_MODEL); reference episodes ('$REF_NAME'): stored for '$(for F in $FAMS; do v="START_REF_$F"; [ -n "${!v:-}" ] && printf '%s ' $F; done)', measured here for '${SFAMS:-none}'"

run_bg() {   # LOGFILE CMD...: runs in a session of its own; TERM is honoured while it runs (rc 75)
  local lf=$1; shift
  setsid "$@" > $lf 2>&1 &
  local gp=$!
  while kill -0 $gp 2>/dev/null; do
    [ $TERMD -eq 0 ] || { kill -TERM -- -$gp 2>/dev/null; sleep 3; log "TERM: stopped (a rerun resumes)"; exit 75; }
    sleep 5
  done
  wait $gp
}
SPS=(); URLS=""; MP=""
stop_all() { local p; [ -n "$MP" ] && kill -TERM -- -$MP 2>/dev/null; for p in "${SPS[@]}"; do kill -TERM -- -$p 2>/dev/null; done; sleep 15
             [ -n "$MP" ] && kill -KILL -- -$MP 2>/dev/null; for p in "${SPS[@]}"; do kill -KILL -- -$p 2>/dev/null; done; SPS=(); MP=""; }
trap 'stop_all; rm -rf $ORCH_TMP' EXIT
serve() {   # MODEL_DIR TAG [ADAPTER_DIR]: one TP1 server per GPU; sets URLS. With an adapter, "rl9b" is the model + that LoRA module
  local model=$1 tag=$2 ad=${3:-} g PORT U p T0 NM=rl9b LA=()
  [ -n "$ad" ] && { NM=start9b; LA=(--enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "rl9b=$ad"); }
  SPS=(); URLS=""
  for g in $(seq 0 $((NGPU - 1))); do
    PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((g + 1)));
      exec setsid env $PYHOME $PY -m vllm.entrypoints.openai.api_server --model $model \
        --served-model-name $NM --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
        --gpu-memory-utilization 0.90 --max-num-seqs $MAX_SEQS --enable-prefix-caching \
        --limit-mm-per-prompt '{"image":0,"video":0}' "${LA[@]}" ) > $EVD/logs/vllm_${tag}_g$g.log 2>&1 &
    SPS+=($!); URLS="${URLS:+$URLS,}http://127.0.0.1:$PORT/v1"
  done
  T0=$(date +%s)
  for U in ${URLS//,/ }; do
    until curl -sf "$U/models" 2>/dev/null | grep -q '"rl9b"'; do
      [ $TERMD -eq 0 ] || { log "TERM while vLLM started: stopped (resumable)"; exit 75; }
      for p in "${SPS[@]}"; do kill -0 $p 2>/dev/null || { log "ABORT: a vLLM server exited ($(grep -ihE 'error' $EVD/logs/vllm_${tag}_g*.log | tail -2 | cut -c1-300))"; exit 25; }; done
      [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
      sleep 10
    done
  done
  log "vLLM ready on $model${ad:+ + LoRA module $ad} ($(( $(date +%s) - T0 )) s; $(grep -hE 'GPU KV cache size' $EVD/logs/vllm_${tag}_g0.log | tail -1 | cut -c1-160))"
}
measure() {   # M MODEL_DIR FAMS METHOD TAG ON CKPT LABEL: the measurement client on the running servers
  local m=$1 model=$2 fams=$3 RC
  mkdir -p $m/logs
  N=gst18 M=$m MERGED=$model URLS=$URLS CONC=$CONC SEED_PHASES="3" SEEDS_T1pub=$T1K CONC_T1pub=$((4 * T1K)) ARMS=sft FAMS="$fams" NO_BACKUP=1 \
    PF_T1pub=$T1PF PF_T4=$P/heldout/T4.jsonl PF_T3=$P/heldout/T3.jsonl PF_T2pub=$T2PF \
    ARM_METHOD="$4" ARM_TAG="$5" ARM_ON="$6" ARM_CKPT="$7" ARM_LABEL="$8" \
    setsid env $PYHOME bash $MEAS >> $m/logs/measure.log 2>&1 &
  MP=$!
  while kill -0 $MP 2>/dev/null; do
    [ $TERMD -eq 0 ] || { log "TERM during the measurement: client and servers stopped (resumable)"; exit 75; }
    sleep 10
  done
  wait $MP; RC=$?; MP=""
  if [ $RC -eq 7 ]; then      # the servers stop and the stage ends before the readouts; finished episodes stay
    log "ABORT: $(paste -sd";" $m/STOPPED.txt | cut -c1-3000)"
    echo "$(date '+%F %T') stage 18 held-out measurement stopped before the readouts: $(paste -sd";" $m/STOPPED.txt | cut -c1-3000)" >> ${CHAIN_DIR:-$WO/dopt_sft}/LOG.txt
  fi
  log "measurement of '$8' END rc=$RC ($(grep -E 'done|ABORT' $m/LOG.txt 2>/dev/null | tail -1 | cut -c1-160))"
  return $RC
}

if [ ! -e $MS/EVAL_DONE ] || { [ -n "$SFAMS" ] && [ ! -e $MSS/EVAL_DONE ]; }; then
  # ---- the start model on this node (a step-6 start lives in the node's /tmp)
  if [ -n "${START_ADAPTER:-}" ]; then
    ASHA=$(sha1sum < $START_ADAPTER/adapter_model.safetensors 2>/dev/null | cut -d' ' -f1)
    [ -n "$ASHA" ] && [ "$ASHA" = "${START_ADAPTER_SHA1:-}" ] || { log "ABORT: $START_ADAPTER sha1 '$ASHA' is not START_ADAPTER_SHA1"; exit 4; }
    if ! { [ -s $START_MODEL/MERGE.json ] && grep -q "${ASHA:0:12}" $START_MODEL/MERGE.json; }; then
      rm -rf $START_MODEL.tmp
      MC="env $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $BASE --adapter $START_ADAPTER --out $START_MODEL.tmp --expect-modules 248"
      log "merging the start adapter $START_ADAPTER (sha1 ${ASHA:0:12}) into $START_MODEL"
      run_bg $EVD/logs/merge_start_$J.log bash -c "$MC --dry-run && exec $MC" \
        && [ -s $START_MODEL.tmp/MERGE.json ] && rm -rf $START_MODEL && mv $START_MODEL.tmp $START_MODEL \
        || { log "ABORT: start merge failed ($(tail -2 $EVD/logs/merge_start_$J.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
    fi
  fi
  [ -s $START_MODEL/MERGE.json ] || { log "ABORT: start weights $START_MODEL/MERGE.json missing"; exit 4; }
fi
if [ ! -e $MS/EVAL_DONE ]; then
  # ---- the gst18 adapter: md5s of the 6 actor files, conversion, merge on the start model
  MD5=$EVD/ckpt_gst18_$N.md5
  if [ ! -s $MD5 ]; then
    (cd $A && md5sum $FILES) > $MD5.tmp && [ "$(wc -l < $MD5.tmp)" -eq 6 ] && mv $MD5.tmp $MD5 || { log "ABORT: md5 of $A failed"; exit 3; }
  fi
  (cd $A && md5sum -c --quiet $MD5) > $EVD/logs/ckpt_gst18_$N.log 2>&1 || { log "ABORT: $A changed since its md5s were taken"; exit 3; }
  if [ ! -s $AD/adapter_model.safetensors ]; then
    run_bg $EVD/logs/convert_gst18_$N.log env $PYHOME $PY -I $EV/src/convert_verl_lora.py $A $AD --base $START_MODEL
  fi
  [ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion failed ($(grep -v DeviceMesh $EVD/logs/convert_gst18_$N.log | tail -2 | tr '\n' ' ' | cut -c1-300))"; exit 3; }
  log "gst18 step $N converted: $(grep -v DeviceMesh $EVD/logs/convert_gst18_$N.log | tail -1 | cut -c1-240)"
  mkdir -p $SPEC      # what the client reads of a served policy (MERGE.json: adapter sha1, r, alpha); no weights are merged
  $PY -I - $AD $START_MODEL > $SPEC/MERGE.json <<'PY' || { log "ABORT: $AD is not a 248-module r64 adapter"; exit 4; }
import hashlib, json, sys
from safetensors import safe_open
ad, start = sys.argv[1:3]
c = json.load(open(ad + "/adapter_config.json"))
n = len(list(safe_open(ad + "/adapter_model.safetensors", "pt").keys()))
assert n == 496 and int(c["r"]) == 64, (n, c["r"])
print(json.dumps({"base": start, "adapter": ad, "adapter_sha1": hashlib.sha1(open(ad + "/adapter_model.safetensors", "rb").read()).hexdigest(),
                  "r": c["r"], "lora_alpha": c["lora_alpha"], "merged": False}))
PY
  log "serving $START_MODEL + LoRA module $AD (sha1 $(sha1sum < $AD/adapter_model.safetensors | cut -c1-12)); no merge"
  serve $START_MODEL gst18 $AD
  measure $MS $SPEC "$FAMS" $ARM "gst18-step$N-adapter" "LoRA module on the gst18 start '$START_NAME', $START_MODEL" \
    "gst18 step $N (gst18/ckpt_gst/global_step_$N/actor)" "gst18 step $N (path stage 18: gst18, from $START_NAME)"; RC=$?
  stop_all
  [ $RC -eq 0 ] || exit $RC
  touch $MS/EVAL_DONE
fi
if [ -n "$SFAMS" ] && [ ! -e $MSS/EVAL_DONE ]; then
  serve $START_MODEL start
  measure $MSS $START_MODEL "$SFAMS" $SARM "gst18-start" "the gst18 start '$START_NAME', $START_MODEL" \
    "gst18 start model '$START_NAME'" "gst18 start model ($START_NAME)"; RC=$?
  stop_all
  [ $RC -eq 0 ] || exit $RC
  touch $MSS/EVAL_DONE
fi
trap 'rm -rf $ORCH_TMP' EXIT
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/gst18_eval keep >> $EVD/logs/backup.log 2>&1 && log "episodes backed up (orchard/project/dopt_b1_9b/gst18_eval)"
N=$N ARM=$ARM SARM=$SARM FAMS="$FAMS" bash $I5/readouts_gst18.sh > $EVD/logs/readouts_gst18.log 2>&1
log "readouts_gst18.sh rc=$? ($(grep -c '^TABLE' $EVD/logs/readouts_gst18.log) tables in $EVD/tables; $(grep -E 'not written|skipped' $EVD/logs/readouts_gst18.log | tr '\n' ' ' | cut -c1-3000))"
# T4 in the stage-98d form: the v4.2 scorer on the stage's 30 episodes, paired with cs3's and with the start's
X=$MS/runs/sft/episodes_T4/$ARM; SA=gst18g$N; CS3_T4=$P/start_ref/cs3/T4
X2=${START_REF_T4:-$MSS/runs/sft/episodes_T4/$SARM}
t4score() {   # REFARM REFGLOB: scores the reference when it has no score file, then the stage's arm against it
  local ref=$1 rg=$2 L=$SCD/t4rev/finn/t4d1
  if [ ! -s $L/score_$ref.json ]; then
    run_bg $EVD/logs/score_$ref.log bash $T4P/score_t4d1.sh $ref "$rg" || { log "T4 scorer: $ref not scored ($(tail -1 $EVD/logs/score_$ref.log | cut -c1-300)); no v4.2 table against it"; return 1; }
  fi
  run_bg $EVD/logs/score_gst18_vs_$ref.log bash $T4P/score_t4d1.sh $SA "$X/*.jsonl" $ref || { log "T4 scorer: $SA against $ref failed ($(tail -1 $EVD/logs/score_gst18_vs_$ref.log | cut -c1-300))"; return 1; }
  cp $SCD/tables/score_${SA}_vs_$ref.md $L/score_$ref.json $L/score_$SA.json $L/pair_${SA}_$ref.json $EVD/tables/ \
    && python3 $T4P/start_rule_t4d1.py $L $SA $ref > $EVD/tables/target_${SA}_vs_$ref.json 2> $EVD/logs/target_$ref.err \
    && log "TABLE $EVD/tables/score_${SA}_vs_$ref.md; target line: $(cut -c1-400 $EVD/tables/target_${SA}_vs_$ref.json)" \
    || log "T4 scorer: tables of $SA against $ref not copied"
}
case " $FAMS " in *" T4 "*)
  export SCD=$R9/t4d1_score; mkdir -p $EVD/tables
  if $PY -I $I5/ep_state.py $X $P/heldout/T4.jsonl 0-2 > $EVD/logs/t4_open.txt; then
    t4score cs3 "$CS3_T4/*.jsonl"
    [ -z "${REF3:-}" ] || t4score tlc17bg112 "$(ref3dir T4)/*.jsonl"
    if [ "$REF_NAME" != cs3 ] && [ "$(ls $X2/*.jsonl 2>/dev/null | wc -l)" -eq 30 ]; then t4score $REF_NAME "$X2/*.jsonl"
    else log "T4 scorer: no v4.2 table against the start: '$REF_NAME' has no 30 held-out T4 episodes in '$X2'"; fi
  else log "T4 scorer: $X: $(paste -sd";" $EVD/logs/t4_open.txt | cut -c1-2000); no v4.2 table"; fi ;;
esac
# the stage's reading and the A8 decision
$PY -I $I5/a8_gst18.py $R9/t4d1_score/t4rev/finn/t4d1 $EVD/tables $N > $EVD/tables/A8_gst18.json.tmp 2> $EVD/logs/a8.err \
  && mv $EVD/tables/A8_gst18.json.tmp $EVD/tables/A8_gst18.json \
  && log "A8: $($PY -c 'import json,sys; d=json.load(open(sys.argv[1])); v=d["vs"]["fcr1g17"]; g=lambda F: {k: v[F][k] for k in ("total","a","b")} if F in v else None; print("accept", d["accept"], "| T1pub raw S_40 vs fcr1g17, all seeds", g("T1pub"), "| seeds 0-2", g("T1pub_s0-2"), "| think at budget", d["think_at_budget"], "| missing", d["missing"])' $EVD/tables/A8_gst18.json | cut -c1-1500)" \
  || log "A8 reading failed ($(tail -1 $EVD/logs/a8.err | cut -c1-300))"
if grep -q '"accept": true' $EVD/tables/A8_gst18.json 2>/dev/null && [ ! -s $R9/merged_gst18g${N}_rounded/MERGE.json ]; then
  MC="env $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $START_MODEL --adapter $AD --out $R9/merged_gst18g${N}_rounded.tmp --expect-modules 248"
  rm -rf $R9/merged_gst18g${N}_rounded.tmp
  run_bg $EVD/logs/merge_keep_$J.log bash -c "$MC" && [ -s $R9/merged_gst18g${N}_rounded.tmp/MERGE.json ] \
    && echo "bf16 storage copy of $START_MODEL + $AD (gst18 step $N): the rounding keeps about a third of the adapter. Serve or train from the start and the adapter, not from this copy." > $R9/merged_gst18g${N}_rounded.tmp/ROUNDED.txt && mv $R9/merged_gst18g${N}_rounded.tmp $R9/merged_gst18g${N}_rounded \
    && (cd $R9/merged_gst18g${N}_rounded && sha1sum * > $R9/merged_gst18g${N}_rounded.SHA1SUMS) && log "accepted: the head is $START_MODEL + $AD; rounded storage copy in $R9/merged_gst18g${N}_rounded" \
    || log "accepted; the rounded storage copy was not written ($(tail -1 $EVD/logs/merge_keep_$J.log | cut -c1-300))"
fi
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/gst18_eval keep >> $EVD/logs/backup.log 2>&1 && log "tables backed up"
rm -rf $ORCH_TMP
exit 0
