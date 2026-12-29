#!/bin/bash
# eval_d1.sh (review of 12-29, JOB1_SPEC_final.md 4.3; from d1_ek, from gst18_ek/eval_gst18.sh): held-out reading of @RUN@ at its last checkpoint (update 40 or the stop step), served as a
# LoRA module on merged_fcr1g17 without a merge. T1pub: 4 circuits x seeds 0-20 on the fixed stack lab27/t1w with harness_rs1 (the t1pubw form); T4 10 x 9 seeds,
# T2pub 10 x 6, T3 10 x 3; B 40. FAMS and D1_EVAL (output dir) from the stage. Tables against fcr1g17, cs3 and tlc17b (readouts_d1.sh).
# Second measurement on the same servers, at the same time: the 24 T4 training boards of Job 4 (data/T4train24_run.jsonl) x seeds 0-2, output meas_tr24. Its tables
# against Job 4's stored lines are made where those lines are (drc job4/read_job4.py).
# The finished T4 score and the replay check run in a CPU job of their own (post_d1.sbatch), so the GPUs go on to the next stage.
# Exit codes: 0 measured; 3 inputs missing; 4 start weights or adapter; 5 files changed; 7 an episode failed twice or a family did not finish; 25 vLLM; 75 TERM (resumable).
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/rs1_prep; RUN=$R9/@RUN@; EVD=${D1_EVAL:-$R9/@A@_eval}; I5=$R9/@A@_ek
T1PF=$R9/rs1_prep/heldout/T1pub.jsonl; T2PF=$R9/lab27/step5/data/T2pub_v1_heldout_lab.jsonl; T4P=$R9/t4d1_prep
BASE=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a; EV=$R9/rl9beval_orch/drc/rl9beval
NGPU=${NGPU:-4}; CONC=${CONC:-30}; MAX_SEQS=${MAX_SEQS:-64}
FAMS=${FAMS:-"T1pub T4 T3 T2pub"}
T1K=$(tr -dc 0-9 < $I5/T1PUB_SEEDS)      # T1pub seeds 0..T1K-1; all its episodes run at once, as the 30 of each other family do
PY=$WO/envs/kshot/bin/python
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/@A@_eval_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP; SPEC=$ORCH_TMP/start_plus_adapter
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
MS=$EVD/meas; MSS=$EVD/meas_start; MTR=$EVD/meas_tr24; TR24=$I5/data/T4train24_run.jsonl; TRP=""
mkdir -p $ORCH_TMP $EVD/logs $MS/logs
CHE=$WO/cache/home_r3b
[ -e $CHE/.seeded ] || { echo "ABORT: $CHE not seeded"; exit 2; }
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
LOG=$EVD/LOG.txt
log() { echo "$(date '+%F %T') [@A@ eval] $*" | tee -a $LOG; }
TERMD=0; trap 'TERMD=1' TERM; trap 'rm -rf $ORCH_TMP' EXIT
MEAS=$I5/measure_orch_d1.sh    # rs1_prep/measure_orch_rs1.sh with SEEDS_<family> (episodes per problem of one family); also the checkpoint text of the episodes differs (adapter served, not merged)
J=${SLURM_JOB_ID:-$$}
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; $NGPU server(s), CONC $CONC per family (T1pub $((4 * T1K)): seeds 0-$((T1K - 1))), families $FAMS"
[ "${T1K:-0}" -ge 3 ] || { log "ABORT: $I5/T1PUB_SEEDS holds no seed count"; exit 3; }
[ -f $RUN/DONE ] || { log "ABORT: $RUN/DONE missing (@A@ has not stopped)"; exit 3; }
N=$(tr -dc 0-9 < $RUN/ckpt_t4/latest_checkpointed_iteration.txt 2>/dev/null)
[ -n "$N" ] && [ "$N" -ge 1 ] || { log "ABORT: no checkpoint in $RUN/ckpt_t4"; exit 3; }
[ -s $RUN/START_USED.env ] || { log "ABORT: $RUN/START_USED.env missing"; exit 3; }
[ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$(cat $MEAS.md5)" ] || { log "ABORT: $MEAS changed"; exit 5; }
(cd $P/heldout && md5sum -c --quiet $P/HELDOUT.md5) || { log "ABORT: $P/heldout fails $P/HELDOUT.md5"; exit 5; }
[ "$(md5sum < $T2PF | cut -d' ' -f1)" = d74694f2d9a4860b7d93d4d8d2d93956 ] || { log "ABORT: $T2PF changed"; exit 5; }
[ "$(sha256sum < $T1PF | cut -c1-8)" = 1c4d2be3 ] || { log "ABORT: $T1PF is not sha256 1c4d2be3"; exit 5; }
[ "$(md5sum < $TR24 | cut -d' ' -f1)" = 3056a254dbf6ea5ef792a500fd8d9420 ] || { log "ABORT: $TR24 is not Job 4's run file"; exit 5; }
(cd $R9/harness_rs1 && md5sum -c --quiet $I5/HARNESS_RS1.md5) || { log "ABORT: harness_rs1 fails HARNESS_RS1.md5"; exit 5; }
(cd $R9/lab27/t1w && md5sum -c --quiet $I5/STACK_t1w.md5) || { log "ABORT: the stack t1w fails STACK_t1w.md5"; exit 5; }
unset START_MODEL START_ADAPTER START_ADAPTER_SHA1 START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3 START_REF_T2pub T2PUB_REF_NAME
source $RUN/START_USED.env
source $I5/REFS_d1.env      # the stored references; START_ADAPTER unset
: "${START_MODEL:?START_USED.env: START_MODEL unset}"
START_NAME=${START_NAME:-start}
REF_NAME=${REF_NAME:-$START_NAME}
ARM=@A@_qwen35_9b_g$N; SARM=@A@start_qwen35_9b
A=$RUN/ckpt_t4/global_step_$N/actor; AD=$EVD/adapter_step$N
FILES="model_world_size_4_rank_0.pt model_world_size_4_rank_1.pt model_world_size_4_rank_2.pt model_world_size_4_rank_3.pt lora_train_meta.json fsdp_config.json"
# families whose start-model episodes are measured here (no stored ones)
SFAMS=""
for F in $FAMS; do
  v="START_REF_$F"; d="${!v:-}"
  if [ -n "$d" ]; then
    [ "$(ls $d/*.jsonl 2>/dev/null | wc -l)" -ge 3 ] || { log "ABORT: $v=$d holds no episodes"; exit 3; }
  else SFAMS="${SFAMS:+$SFAMS }$F"; fi
done
log "@A@ step $N on start '$START_NAME' ($START_MODEL); reference episodes ('$REF_NAME'): stored for '$(for F in $FAMS; do v="START_REF_$F"; [ -n "${!v:-}" ] && printf '%s ' $F; done)', measured here for '${SFAMS:-none}'"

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
stop_all() { local p; [ -n "${TRP:-}" ] && { kill -TERM $TRP 2>/dev/null; TRP=""; }; [ -n "$MP" ] && kill -TERM -- -$MP 2>/dev/null; for p in "${SPS[@]}"; do kill -TERM -- -$p 2>/dev/null; done; sleep 15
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
  N=@A@ M=$m MERGED=$model URLS=$URLS CONC=$CONC SEED_PHASES="3" SEEDS_T1pub=$T1K CONC_T1pub=$((4 * T1K)) ARMS=sft FAMS="$fams" NO_BACKUP=1 NO_VERIFY=1 SEEDS_T4=${NS_T4:-9} CONC_T4=${NC_T4:-90} SEEDS_T2pub=6 CONC_T2pub=60 \
    PF_T1pub=$T1PF PF_T4=${FILE_T4:-$P/heldout/T4.jsonl} PF_T3=$P/heldout/T3.jsonl PF_T2pub=$T2PF \
    ARM_METHOD="$4" ARM_TAG="$5" ARM_ON="$6" ARM_CKPT="$7" ARM_LABEL="$8" \
    setsid env $PYHOME bash $MEAS >> $m/logs/measure.log 2>&1 &
  MP=$!
  while kill -0 $MP 2>/dev/null; do
    [ $TERMD -eq 0 ] || { kill -TERM -- -$MP 2>/dev/null; log "TERM during the measurement: client and servers stopped (resumable)"; exit 75; }
    sleep 10
  done
  wait $MP; RC=$?; MP=""
  if [ $RC -eq 7 ]; then      # the servers stop and the stage ends before the readouts; finished episodes stay
    log "ABORT: $(paste -sd";" $m/STOPPED.txt | cut -c1-3000)"
    echo "$(date '+%F %T') @A@ held-out measurement stopped before the readouts: $(paste -sd";" $m/STOPPED.txt | cut -c1-3000)" >> ${CHAIN_DIR:-$WO/dopt_sft}/LOG.txt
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
  # ---- the @A@ adapter: md5s of the 6 actor files, conversion, merge on the start model
  MD5=$EVD/ckpt_$N.md5
  if [ ! -s $MD5 ]; then
    (cd $A && md5sum $FILES) > $MD5.tmp && [ "$(wc -l < $MD5.tmp)" -eq 6 ] && mv $MD5.tmp $MD5 || { log "ABORT: md5 of $A failed"; exit 3; }
  fi
  (cd $A && md5sum -c --quiet $MD5) > $EVD/logs/ckpt_$N.log 2>&1 || { log "ABORT: $A changed since its md5s were taken"; exit 3; }
  if [ ! -s $AD/adapter_model.safetensors ]; then
    run_bg $EVD/logs/convert_@A@_$N.log env $PYHOME $PY -I $EV/src/convert_verl_lora.py $A $AD --base $START_MODEL
  fi
  [ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion failed ($(grep -v DeviceMesh $EVD/logs/convert_@A@_$N.log | tail -2 | tr '\n' ' ' | cut -c1-300))"; exit 3; }
  log "@A@ step $N converted: $(grep -v DeviceMesh $EVD/logs/convert_@A@_$N.log | tail -1 | cut -c1-240)"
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
  serve $START_MODEL @A@ $AD
  TRP=""
  if [ ! -e $MTR/EVAL_DONE ]; then      # a second client in a subshell; ended by stop_all through TRP
    ( trap - EXIT; trap 'TERMD=1' TERM; SPS=(); MP=""; NS_T4=3; NC_T4=72; FILE_T4=$TR24
      measure $MTR $SPEC "T4" $ARM "@A@-step$N-adapter" "LoRA module on the @A@ start '$START_NAME', $START_MODEL" \
        "@A@ step $N (@RUN@/ckpt_t4/global_step_$N/actor)" "@A@ step $N on the 24 T4 training boards" && touch $MTR/EVAL_DONE ) &
    TRP=$!
  fi
  measure $MS $SPEC "$FAMS" $ARM "@A@-step$N-adapter" "LoRA module on the @A@ start '$START_NAME', $START_MODEL" \
    "@A@ step $N (@RUN@/ckpt_t4/global_step_$N/actor)" "@A@ step $N (@RUN@, from $START_NAME)"; RC=$?
  if [ -n "$TRP" ] && [ $RC -eq 0 ]; then
    while kill -0 $TRP 2>/dev/null; do [ $TERMD -eq 0 ] || { log "TERM: stopped (resumable)"; exit 75; }; sleep 10; done
    wait $TRP; log "24 training boards: rc=$? ($(ls $MTR/runs/sft/episodes_T4/$ARM/*.jsonl 2>/dev/null | wc -l) of 72 episodes)"; TRP=""
  fi
  stop_all
  [ $RC -eq 0 ] || exit $RC
  touch $MS/EVAL_DONE
fi
if [ -n "$SFAMS" ] && [ ! -e $MSS/EVAL_DONE ]; then
  serve $START_MODEL start
  measure $MSS $START_MODEL "$SFAMS" $SARM "@A@-start" "the @A@ start '$START_NAME', $START_MODEL" \
    "@A@ start model '$START_NAME'" "@A@ start model ($START_NAME)"; RC=$?
  stop_all
  [ $RC -eq 0 ] || exit $RC
  touch $MSS/EVAL_DONE
fi
trap 'rm -rf $ORCH_TMP' EXIT
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/@A@_eval keep >> $EVD/logs/backup.log 2>&1 && log "episodes backed up (orchard/project/dopt_b1_9b/@A@_eval)"
N=$N ARM=$ARM SARM=$SARM FAMS="$FAMS" bash $I5/readouts_d1.sh > $EVD/logs/readouts_d1.log 2>&1
log "readouts_d1.sh rc=$? ($(grep -c '^TABLE' $EVD/logs/readouts_d1.log) tables in $EVD/tables; $(grep -E 'not written|skipped' $EVD/logs/readouts_d1.log | tr '\n' ' ' | cut -c1-3000))"
J=$(sbatch --parsable --export=HOME,USER,PATH,D1_EVD=$EVD,D1_N=$N,D1_ARM=$ARM,"D1_FAMS=${FAMS// /+}" -o $EVD/logs/post_job.out $I5/post_d1.sbatch 2>&1) && echo "$J" > $EVD/POST_JOB
log "finished T4 score, reading and replay check: job $J"
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/@A@_eval keep >> $EVD/logs/backup.log 2>&1 && log "tables backed up"
rm -rf $ORCH_TMP
exit 0
