#!/bin/bash
# run_t1pubo.sh (stage 18 order 12-29 04:10, Part A2; from t1pubw/run_t1pubw.sh): held-out T1pub on the t1op interface, 4 circuits x seeds 0-20.
#   problems t1op_prep/heldout/T1pub_t1op.jsonl (sha256 a7b71f35), harness harness_t1opw, solver stack lab27/t1opw/stack
#   cs3      base Qwen3.5-9B + the exact LoRA run3/final            fcr1g17  merged_fcr1g17
#   tlc17b   step 112, LoRA module on merged_fcr1g17, no merge: only if A8 of t1pubw_eval reads accept = true at this stage's first start (state/LINES)
# Sampling and budgets as in stage 17's evaluation: vLLM 0.29.0 bf16, max-model-len 131072, gpu-mem .90, prefix caching, max-num-seqs 64 (48 for cs3),
# B 40, think budget 8000, answer cap 1024, T 1.0, top-p .95, top-k 20, presence penalty 1.5, k_recent 3. Method names, and so the episode ids and sampling
# seeds, are those of the stored lines. 84 episodes at once per line, the lines at the same time.
# Order: episodes; servers stopped; first prompts, score, tables, md5 list, Drive. The replay check is a job of its own without GPUs (verify_t1pubo.sbatch,
# 32 CPUs, submitted at the first start): it checks episodes as they land and does not hold this node's GPUs.
# A failed episode is moved to <line>/failed_rerun and run again, up to 3 tries. Per-decision checkpoints: a rerun resumes.
# Exit codes: 0 done; 3 inputs; 8 a line not complete after 3 tries; 10 first prompts differ; 12 tables; 25 vLLM; 75 TERM (resumable).
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; X=$R9/t1pubo; OUT=$R9/t1pubo_eval; H=$R9/harness_t1opw; SOLV=$WO/dopt/solvers
STACK=$R9/lab27/t1opw/stack; PF=$R9/t1op_prep/heldout/T1pub_t1op.jsonl; SEEDS=0-20; NEP=84; NC=84
MODEL=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
RUN3=$R9/adapters/run3/final; TLC=$R9/tlc17b_eval/adapter_step112; MERGED=$R9/merged_fcr1g17
PY=$WO/envs/kshot/bin/python; NCPU=${SLURM_CPUS_ON_NODE:?SLURM_CPUS_ON_NODE unset}
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
TMP=/tmp/t1pubo_${SLURM_JOB_ID:-$$}; export TMPDIR=$TMP
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
CHE=$WO/cache/home_r3b
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache FLASHINFER_WORKSPACE_BASE=$CHE \
TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
mkdir -p $TMP/agf $OUT/logs $OUT/state $OUT/tables
LOG=$OUT/RUN_LOG.txt
log() { echo "$(date '+%F %T') [t1pubo] $*" | tee -a $LOG; }
if [ ! -s $OUT/state/LINES ]; then
  A8=$R9/t1pubw_eval/tables/A8_tlc17b_t1pubw.json
  ACC=$($PY -I -c "import json, sys; print(json.load(open(sys.argv[1]))[\"accept\"])" $A8 2>/dev/null || echo "not there")
  [ "$ACC" = True ] && echo "tlc17b fcr1g17 cs3" > $OUT/state/LINES || echo "fcr1g17 cs3" > $OUT/state/LINES
  log "A8 of t1pubw_eval: accept $ACC; lines: $(cat $OUT/state/LINES)"
fi
ALL=$(cat $OUT/state/LINES)
declare -A NAME=([tlc17b]=tlc17b_qwen35_9b_g112 [fcr1g17]=fcr1_qwen35_9b_g17 [cs3]=cs3_qwen35_9b) SET=([tlc17b]=merged [fcr1g17]=merged [cs3]=base) \
  MN=([tlc17b]=tlc17b [fcr1g17]=fcr1g17 [cs3]=sft9b_r3) EP=() SRV=() URLS=() CP=() TRY=()
for L in $ALL; do EP[$L]=$OUT/meas_$L/runs/sft/episodes_T1pub; done
kill_g() { local p; for p in "$@"; do kill -TERM -- -$p 2>/dev/null; done; }
stop_set() { kill_g ${SRV[$1]:-}; sleep 15; local p; for p in ${SRV[$1]:-}; do kill -KILL -- -$p 2>/dev/null; done; SRV[$1]=""; }
stop_all() { local s; kill_g ${CP[@]:-}; for s in "${!SRV[@]}"; do [ -n "${SRV[$s]}" ] && stop_set $s; done; }
TERMD=0; trap 'TERMD=1' TERM; trap 'stop_all; rm -rf $TMP' EXIT
term() { [ $TERMD -eq 0 ] || { log "TERM: clients and servers stopped (a rerun resumes from the checkpoints)"; exit 75; }; }

log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}, $NCPU CPUs; $NC episodes at once per line"
[ "$(sha256sum < $PF | cut -c1-8)" = a7b71f35 ] || { log "ABORT: $PF is not sha256 a7b71f35"; exit 3; }
[ "$(cat $H/COMMIT)" = 55159df ] && [ -f $H/dopt/FORMAT_V2 ] && (cd $H && md5sum -c --quiet $X/HARNESS_T1OPW.md5) > $OUT/logs/harness_md5.log 2>&1 || { log "ABORT: harness $H"; exit 3; }
(cd $R9/lab27/t1opw && md5sum -c --quiet $X/STACK_t1opw.md5) > $OUT/logs/stack_md5.log 2>&1 || { log "ABORT: $STACK fails STACK_t1opw.md5"; exit 3; }
[ "$(sha1sum < $RUN3/adapter_model.safetensors | cut -c1-12)" = 072eadbc1d5d ] || { log "ABORT: $RUN3 sha1"; exit 3; }
[ "$(sha1sum < $TLC/adapter_model.safetensors | cut -c1-12)" = 0a76d1150086 ] || { log "ABORT: $TLC sha1"; exit 3; }
(cd $MERGED && sha1sum -c --quiet $MERGED.SHA1SUMS) > $OUT/logs/merged_sha1.log 2>&1 || { log "ABORT: $MERGED fails its SHA1SUMS"; exit 3; }
[ -e $CHE/.seeded ] || { log "ABORT: $CHE not seeded"; exit 3; }

open_eps() { $PY -I $X/ep_state.py ${EP[$1]}/${NAME[$1]} $PF $SEEDS; }      # exit 0 all finished, 3 some open
serve() {   # SET "GPUS" vllm args...
  local s=$1 gpus=$2 g PORT; shift 2; SRV[$s]=""; URLS[$s]=""
  for g in $gpus; do
    PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((g + 1)))
      exec setsid env $PYHOME $PY -m vllm.entrypoints.openai.api_server --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
        --gpu-memory-utilization 0.90 --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' "$@" ) > $OUT/logs/vllm_${s}_g$g.log 2>&1 &
    SRV[$s]="${SRV[$s]} $!"; URLS[$s]="${URLS[$s]:+${URLS[$s]},}http://127.0.0.1:$PORT/v1"
  done
}
ready() {   # every server of a line's set answers with the line's model name
  local L U p s T0=$(date +%s)
  for L in $LINES_; do s=${SET[$L]}; for U in ${URLS[$s]//,/ }; do
    until curl -sf "$U/models" 2>/dev/null | grep -q "\"${MN[$L]}\""; do
      term
      for p in ${SRV[$s]}; do kill -0 $p 2>/dev/null || { log "ABORT: a $s vLLM server exited ($(grep -ihE error $OUT/logs/vllm_${s}_g*.log | tail -2 | cut -c1-300))"; exit 25; }; done
      [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: $s vLLM not ready in 30 min"; exit 25; }
      sleep 10
    done
  done; log "$L: served as '${MN[$L]}' by ${URLS[$s]}"; done
}
henv() {   # the harness's environment with the T1pub solver stack, as in measure_orch_tlc17b.sh
  export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh
  export DOPT_CODE=$H PYTHONPATH=$H DOPT_AGFEAS=$STACK/agfeas AGF_TMP=$TMP/agf OMP_NUM_THREADS=1; }
hrun() {   # LOGFILE args: a harness command in a session of its own; TERM is honoured while it runs
  local lf=$1 rc; shift
  ( henv; exec setsid env $PYHOME $DOPT_PY "$@" ) >> $lf 2>&1 &
  CP[run]=$!
  while kill -0 ${CP[run]} 2>/dev/null; do term; sleep 5; done
  wait ${CP[run]}; rc=$?; unset "CP[run]"; return $rc
}
client() {   # LINE ACTOR CKPT; runs in the background of start_client: exec keeps its pid, setsid makes that pid the group stop_all signals
  local L=$1; mkdir -p ${EP[$L]}/${NAME[$L]}; henv
  exec setsid env $PYHOME $DOPT_PY -m dopt.cli llm --problems $PF --base-url ${URLS[${SET[$L]}]} --model ${MN[$L]} --tokenizer $MODEL --method ${NAME[$L]} \
    --actor-id "$2" --checkpoint "$3" --seeds 21 --concurrency $NC --think-budget 8000 --answer-cap 1024 --max-model-len 131072 --temperature 1.0 --top-p 0.95 \
    --top-k 20 --presence-penalty 1.5 --no-token-ids --out ${EP[$L]} >> $OUT/logs/client_$L.log 2>&1
}
start_client() {
  case $1 in
    tlc17b) client tlc17b "Qwen/Qwen3.5-9B@c2022362+tlc17b-step112-adapter@0a76d1150086(LoRA module on the tlc17b start 'fcr1g17', $MERGED)" \
      "tlc17b step 112 (LoRA r/alpha 64 128, served as a LoRA module on the start, not merged; $TLC)" & ;;
    fcr1g17) client fcr1g17 "Qwen/Qwen3.5-9B@c2022362+fcr1-step17-adapter@67fe0ef47b02(merged on the fcr1 start 'pkb1g18', $R9/merged_pkb1g18)" \
      "fcr1 step 17 (fcr1/ckpt_gpg/global_step_17/actor) (LoRA r/alpha 64 128.0, merged bf16; $MERGED)" & ;;
    cs3) client cs3 "Qwen/Qwen3.5-9B@c2022362+run3-adapter@072eadbc1d5d" "$RUN3 sha1 072eadbc1d5d r/alpha 64 32" & ;;
  esac
  CP[$1]=$!
}

LINES_=""; for L in $ALL; do open_eps $L > $OUT/state/open_$L.txt || LINES_="$LINES_ $L"; done
if [ -n "$LINES_" ]; then
  hrun $OUT/logs/T1pub.check.log -m dopt.solver_check $PF --per source --n 1 --out $OUT/state/T1pub.check.json \
    && log "T1pub solver check exact on $STACK" || { log "ABORT: T1pub solver check ($OUT/logs/T1pub.check.log)"; exit 3; }
  NEED=" $(for L in $LINES_; do echo ${SET[$L]}; done | sort -u | tr '\n' ' ')"
  GM="0 1"; GB="2 3"; case " $ALL " in *" tlc17b "*) GM="0 1 2"; GB="3" ;; esac; [ "$NEED" = " merged " ] && GM="0 1 2 3"; [ "$NEED" = " base " ] && GB="0 1 2 3"
  case "$NEED" in *merged*) serve merged "$GM" --model $MERGED --served-model-name fcr1g17 --max-num-seqs 64 --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "tlc17b=$TLC" ;; esac
  case "$NEED" in *base*) serve base "$GB" --model $MODEL --served-model-name base --max-num-seqs 48 --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b_r3=$RUN3" ;; esac
  ready
  if [ ! -s $OUT/state/VERIFY_JOB ]; then
    J=$(sbatch --parsable --export=HOME,USER,PATH $X/verify_t1pubo.sbatch 2>&1) && echo "$J" > $OUT/state/VERIFY_JOB
    log "replay check: job $J"
  fi
  T0=$(date +%s); LP=$T0
  for L in $LINES_; do TRY[$L]=1; start_client $L; log "$L: $(wc -l < $OUT/state/open_$L.txt) episodes of seeds $SEEDS start"; done
  while [ ${#CP[@]} -gt 0 ]; do
    term
    for L in "${!CP[@]}"; do
      kill -0 ${CP[$L]} 2>/dev/null && continue
      wait ${CP[$L]}; rc=$?; unset "CP[$L]"
      if open_eps $L > $OUT/state/open_$L.txt; then
        log "$L: seeds $SEEDS complete, client exit $rc, $(( $(date +%s) - T0 )) s"
        case $L in cs3) stop_set base ;; *) [ -n "${CP[tlc17b]:-}${CP[fcr1g17]:-}" ] || stop_set merged ;; esac
      else
        log "$L: client exit $rc, try ${TRY[$L]}, open: $(paste -sd';' $OUT/state/open_$L.txt | cut -c1-600)"
        mkdir -p ${EP[$L]}/${NAME[$L]}/failed_rerun
        grep ' failed: ' $OUT/state/open_$L.txt | cut -d' ' -f1 | while read -r e; do mv ${EP[$L]}/${NAME[$L]}/$e.jsonl ${EP[$L]}/${NAME[$L]}/failed_rerun/$e.jsonl.try${TRY[$L]}_${SLURM_JOB_ID:-0}; done
        [ ${TRY[$L]} -lt 3 ] || { log "ABORT: $L not complete after 3 tries"; exit 8; }
        TRY[$L]=$(( TRY[$L] + 1 )); start_client $L
      fi
    done
    if [ $(( $(date +%s) - LP )) -ge 600 ]; then
      LP=$(date +%s); log "finished:$(for L in $ALL; do printf ' %s %s/%s' $L $(ls ${EP[$L]}/${NAME[$L]}/*.jsonl 2>/dev/null | wc -l) $NEP; done)"
    fi
    sleep 10
  done
fi
stop_all
# ---- first prompts, tables, md5 list, Drive; the replay check goes on in its own job
$PY -I $X/ctx0.py $(for L in $ALL; do echo ${EP[$L]}/${NAME[$L]}; done) > $OUT/state/ctx0.txt 2>&1 && CX=0 || CX=1
log "$(tail -1 $OUT/state/ctx0.txt)"
for L in $ALL; do hrun $OUT/logs/score_$L.log -m dopt.cli score --episodes ${EP[$L]} --out $OUT/meas_$L/runs/sft/score_T1pub.json; done
TB=0; bash $X/tables_t1pubo.sh "$ALL" > $OUT/logs/tables.log 2>&1 || TB=1
log "tables rc=$TB: $(grep -c '^TABLE' $OUT/logs/tables.log) in $OUT/tables; $(grep '^PAIR' $OUT/logs/tables.log | tr '\n' ' ' | cut -c1-1500)"
(cd $OUT && for L in $ALL; do md5sum meas_$L/runs/sft/episodes_T1pub/${NAME[$L]}/*.jsonl; done; md5sum tables/*) > $OUT/MD5_t1pubo.txt.tmp && mv $OUT/MD5_t1pubo.txt.tmp $OUT/MD5_t1pubo.txt
log "md5 list: $OUT/MD5_t1pubo.txt ($(grep -c episodes_T1pub $OUT/MD5_t1pubo.txt) episodes)"
~/bin/gbk.sh $OUT orchard/project/dopt_b1_9b/t1pubo_eval keep >> $TMP/backup.log 2>&1 && log "backed up to gdrive:dopt_backup/orchard/project/dopt_b1_9b/t1pubo_eval" \
  || log "Drive copy failed: $(tail -1 $TMP/backup.log | cut -c1-300)"
[ $CX -eq 0 ] || { log "ABORT: first prompts differ"; exit 10; }
[ $TB -eq 0 ] || { log "ABORT: tables ($OUT/logs/tables.log)"; exit 12; }
touch $OUT/T1PUBO_DONE; log "END (episodes and tables; replay check: job $(cat $OUT/state/VERIFY_JOB 2>/dev/null), $OUT/state/verify_job.out)"
exit 0
