#!/bin/bash
# eval_cs4.sh (path stage 16, 12-26): stage 15's eval_mpr1.sh for merged_cs4. One held-out measurement of $R9/merged_cs4, four families: T1pub (4 x 3),
# T4 (10 x 3), T3 (10 x 3), T2pub (10 x 3), seeds 0-2, B 40 (rs1_prep/measure_orch_rs1.sh, harness_rs1). Readings: own target T1pub total S_40 against
# cs3; every family against cs3 and fcr1g17 with (a), (b), se over problems and over seeds; think at budget per family (tables/READING_cs4.json).
# Exit codes: 0 measured; 3 inputs missing; 5 files changed; 25 vLLM; 75 TERM (resumable).
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/rs1_prep; EVD=${CS4_EVAL:-$R9/cs4_eval}; I5=$R9/cs4/eval; MODEL=$R9/merged_cs4
T2PF=$R9/lab27/step5/data/T2pub_v1_heldout_lab.jsonl; T4P=$R9/t4d1_prep
BASE=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a; EV=$R9/rl9beval_orch/drc/rl9beval
NGPU=${NGPU:-4}; CONC=${CONC:-30}; MAX_SEQS=${MAX_SEQS:-64}
FAMS=${FAMS:-"T1pub T4 T3 T2pub"}
PY=$WO/envs/kshot/bin/python
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export ORCH_TMP=/tmp/cs4_eval_${SLURM_JOB_ID:-$$}; export TMPDIR=$ORCH_TMP
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
MS=$EVD/meas
mkdir -p $ORCH_TMP $EVD/logs $MS/logs
CHE=$WO/cache/home_r3b
[ -e $CHE/.seeded ] || { echo "ABORT: $CHE not seeded"; exit 2; }
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
LOG=$EVD/LOG.txt
log() { echo "$(date '+%F %T') [cs4 eval] $*" | tee -a $LOG; }
TERMD=0; trap 'TERMD=1' TERM; trap 'rm -rf $ORCH_TMP' EXIT
MEAS=$I5/measure_orch_cs4.sh    # rs1_prep/measure_orch_rs1.sh, unchanged
J=${SLURM_JOB_ID:-$$}
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; $NGPU server(s), CONC $CONC per family, families $FAMS"
[ -s $MODEL/MERGE.json ] || { log "ABORT: $MODEL/MERGE.json missing"; exit 3; }
[ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$(cat $MEAS.md5)" ] || { log "ABORT: $MEAS changed"; exit 5; }
(cd $P/heldout && md5sum -c --quiet $P/HELDOUT.md5) || { log "ABORT: $P/heldout fails $P/HELDOUT.md5"; exit 5; }
[ "$(md5sum < $T2PF | cut -d' ' -f1)" = d74694f2d9a4860b7d93d4d8d2d93956 ] || { log "ABORT: $T2PF changed"; exit 5; }
source $I5/REFS_cs4.env
ARM=cs4_qwen35_9b_ft1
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
  N=cs4 M=$m MERGED=$model URLS=$URLS CONC=$CONC SEED_PHASES="3" ARMS=sft FAMS="$fams" NO_BACKUP=1 \
    PF_T1pub=$P/heldout/T1pub.jsonl PF_T4=$P/heldout/T4.jsonl PF_T3=$P/heldout/T3.jsonl PF_T2pub=$T2PF \
    ARM_METHOD="$4" ARM_TAG="$5" ARM_ON="$6" ARM_CKPT="$7" ARM_LABEL="$8" \
    setsid env $PYHOME bash $MEAS >> $m/logs/measure.log 2>&1 &
  MP=$!
  while kill -0 $MP 2>/dev/null; do
    [ $TERMD -eq 0 ] || { log "TERM during the measurement: client and servers stopped (resumable)"; exit 75; }
    sleep 10
  done
  wait $MP; RC=$?; MP=""
  log "measurement of '$8' END rc=$RC ($(grep -E 'done|ABORT' $m/LOG.txt 2>/dev/null | tail -1 | cut -c1-160))"
  return $RC
}
if [ ! -e $MS/EVAL_DONE ]; then
  serve $MODEL cs4
  measure $MS $MODEL "$FAMS" $ARM "cs4-merged" "merged_cs4 (supervised fit from base), $MODEL" "cs4 (cs4/fit/work/run/final)" "merged_cs4 (path stage 16)"; RC=$?
  stop_all
  [ $RC -eq 0 ] || exit $RC
  touch $MS/EVAL_DONE
fi
trap 'rm -rf $ORCH_TMP' EXIT
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/cs4_eval keep >> $EVD/logs/backup.log 2>&1 && log "episodes backed up (orchard/project/dopt_b1_9b/cs4_eval)"
ARM=$ARM FAMS="$FAMS" bash $I5/readouts_cs4.sh > $EVD/logs/readouts_cs4.log 2>&1
log "readouts_cs4.sh rc=$? ($(grep -c '^TABLE' $EVD/logs/readouts_cs4.log) tables in $EVD/tables; $(grep -E 'not written|skipped' $EVD/logs/readouts_cs4.log | tr '\n' ' ' | cut -c1-400))"
# T4 finished S_40: the v4.2 scorer on the 30 episodes, paired with cs3's and fcr1g17's
X=$MS/runs/sft/episodes_T4/$ARM; SA=cs4; CS3_T4=$P/start_ref/cs3/T4; X2=$START_REF_T4
t4score() {   # REFARM REFGLOB: scores the reference when it has no score file, then the stage's arm against it
  local ref=$1 rg=$2 L=$SCD/t4rev/finn/t4d1
  if [ ! -s $L/score_$ref.json ]; then
    run_bg $EVD/logs/score_$ref.log bash $T4P/score_t4d1.sh $ref "$rg" || { log "T4 scorer: $ref not scored ($(tail -1 $EVD/logs/score_$ref.log | cut -c1-300)); no v4.2 table against it"; return 1; }
  fi
  run_bg $EVD/logs/score_cs4_vs_$ref.log bash $T4P/score_t4d1.sh $SA "$X/*.jsonl" $ref || { log "T4 scorer: $SA against $ref failed ($(tail -1 $EVD/logs/score_cs4_vs_$ref.log | cut -c1-300))"; return 1; }
  cp $SCD/tables/score_${SA}_vs_$ref.md $L/score_$ref.json $L/score_$SA.json $L/pair_${SA}_$ref.json $EVD/tables/ \
    && python3 $T4P/start_rule_t4d1.py $L $SA $ref > $EVD/tables/target_${SA}_vs_$ref.json 2> $EVD/logs/target_$ref.err \
    && log "TABLE $EVD/tables/score_${SA}_vs_$ref.md; target line: $(cut -c1-400 $EVD/tables/target_${SA}_vs_$ref.json)" \
    || log "T4 scorer: tables of $SA against $ref not copied"
}
export SCD=$R9/t4d1_score; mkdir -p $EVD/tables
if [ "$(ls $X/*.jsonl 2>/dev/null | wc -l)" -eq 30 ]; then
  t4score cs3 "$CS3_T4/*.jsonl"
  t4score fcr1g17 "$X2/*.jsonl"
else log "T4 scorer: $X does not hold 30 episodes; no v4.2 table"; fi
$PY -I $I5/reading_cs4.py $R9/t4d1_score/t4rev/finn/t4d1 $EVD/tables > $EVD/tables/READING_cs4.json.tmp 2> $EVD/logs/reading.err && mv $EVD/tables/READING_cs4.json.tmp $EVD/tables/READING_cs4.json \
  && log "TABLE $EVD/tables/READING_cs4.json" || log "reading failed ($(tail -1 $EVD/logs/reading.err | cut -c1-300))"
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/cs4_eval keep >> $EVD/logs/backup.log 2>&1 && log "tables backed up"
exit 0
