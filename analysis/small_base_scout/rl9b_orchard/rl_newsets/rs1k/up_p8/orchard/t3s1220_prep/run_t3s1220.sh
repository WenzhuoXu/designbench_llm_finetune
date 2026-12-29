#!/bin/bash
# run_t3s1220.sh (coordinator order 12-28 22:40, part B): held-out T3, seeds 12-20, for cs3 (base Qwen3.5-9B + the exact LoRA run3/final) and
# fcr1g17 (merged_fcr1g17), 10 problems x 9 seeds per line, with the conditions of the drc blocks (done_c2/code/seeds_ext_t3t2.sh): vLLM 0.29.0
# bf16, max-model-len 131072, gpu-mem .90, prefix caching, max-num-seqs 48 (cs3) / 64 (fcr1g17); harness 55159df, B 40, think budget 8000,
# answer cap 1024, T 1.0, top-p .95, top-k 20, presence penalty 1.5, k_recent 3. Here two servers per line (GPUs 0-1 cs3, 2-3 fcr1g17), both
# lines at once, 90 episodes at once per line. Problem file: rs1_prep/heldout/T3.jsonl = drc done_c2/data/T3.jsonl (sha256 10261468) for both lines.
# (The drc cs3 blocks carry meas/data/v4.1/T3/heldout.jsonl, sha256 3a9e29ad: the same problems, other private reference designs. The reference
# enters the footer score only, so cs3's footer scores are comparable across seeds 0-20 only after rescoring on the record file, as the tables do.)
# Output, names as in drc seeds_ext: $OUT/meas_cs3_T3/runs/sft/episodes_T3/cs3_qwen35_9b, $OUT/meas_fcr1g17_T3/runs/episodes_T3/fcr1_qwen35_9b_g17.
# A failed episode is moved to <line>/failed_rerun and run again, up to 3 tries. Per-decision checkpoints: a rerun resumes.
# Exit codes: 0 done; 3 inputs; 8 a line not complete after 3 tries; 10 first prompts differ; 11 verify not clean; 25 vLLM; 75 TERM (resumable).
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; X=$R9/t3s1220; OUT=$R9/seeds_ext; H=$R9/harness_rs1; SOLV=$WO/dopt/solvers
PF=$R9/rs1_prep/heldout/T3.jsonl; SEEDS=12-20; NEP=90
MODEL=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
ADAPTER=$R9/adapters/run3/final; MERGED=$R9/merged_fcr1g17
PY=$WO/envs/kshot/bin/python; NCPU=${SLURM_CPUS_ON_NODE:?SLURM_CPUS_ON_NODE unset}
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
TMP=/tmp/t3s1220_${SLURM_JOB_ID:-$$}; export TMPDIR=$TMP
export VLLM_CACHE_ROOT=$WO/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$WO/cache/xdg
CHE=$WO/cache/home_r3b
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache FLASHINFER_WORKSPACE_BASE=$CHE \
TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
mkdir -p $TMP $OUT/logs $OUT/state
LOG=$OUT/RUN_LOG_T3_s12-20.txt
log() { echo "$(date '+%F %T') [t3s1220] $*" | tee -a $LOG; }
declare -A SRV=() URLS=() EP=() NAME=()
EP[cs3]=$OUT/meas_cs3_T3/runs/sft/episodes_T3; NAME[cs3]=cs3_qwen35_9b
EP[fcr1g17]=$OUT/meas_fcr1g17_T3/runs/episodes_T3; NAME[fcr1g17]=fcr1_qwen35_9b_g17
declare -A CP=()
kill_g() { local p; for p in "$@"; do kill -TERM -- -$p 2>/dev/null; done; }
stop_line() { kill_g ${SRV[$1]:-}; sleep 15; local p; for p in ${SRV[$1]:-}; do kill -KILL -- -$p 2>/dev/null; done; SRV[$1]=""; }
stop_all() { local L; kill_g ${CP[@]:-}; for L in "${!SRV[@]}"; do [ -n "${SRV[$L]}" ] && stop_line $L; done; }
TERMD=0; trap 'TERMD=1' TERM; trap 'stop_all; rm -rf $TMP' EXIT
term() { [ $TERMD -eq 0 ] || { log "TERM: clients and servers stopped (a rerun resumes from the checkpoints)"; exit 75; }; }

log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}, $NCPU CPUs"
[ "$(sha256sum < $PF | cut -c1-8)" = 10261468 ] || { log "ABORT: $PF is not sha256 10261468"; exit 3; }
[ "$(cat $H/COMMIT)" = 55159df ] && [ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: harness $H"; exit 3; }
[ "$(sha1sum < $ADAPTER/adapter_model.safetensors | cut -c1-12)" = 072eadbc1d5d ] || { log "ABORT: $ADAPTER sha1"; exit 3; }
(cd $MERGED && sha1sum -c --quiet $MERGED.SHA1SUMS) > $OUT/logs/merged_sha1.log 2>&1 || { log "ABORT: $MERGED fails its SHA1SUMS"; exit 3; }
[ -e $CHE/.seeded ] || { log "ABORT: $CHE not seeded"; exit 3; }

open_eps() { $PY -I $X/ep_state.py ${EP[$1]}/${NAME[$1]} $PF $SEEDS; }      # exit 0 all finished, 3 some open
serve() {   # LINE CHECKNAME "GPUS" vllm args...
  local L=$1 chk=$2 gpus=$3 g PORT; shift 3; SRV[$L]=""; URLS[$L]=""; CHK[$L]=$chk
  for g in $gpus; do
    PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((g + 1)))
      exec setsid env $PYHOME $PY -m vllm.entrypoints.openai.api_server --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
        --gpu-memory-utilization 0.90 --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' "$@" ) > $OUT/logs/vllm_${L}_g$g.log 2>&1 &
    SRV[$L]="${SRV[$L]} $!"; URLS[$L]="${URLS[$L]:+${URLS[$L]},}http://127.0.0.1:$PORT/v1"
  done
}
declare -A CHK=()
ready() {
  local L U p T0=$(date +%s)
  for L in $LINES_; do for U in ${URLS[$L]//,/ }; do
    until curl -sf "$U/models" 2>/dev/null | grep -q "\"${CHK[$L]}\""; do
      term
      for p in ${SRV[$L]}; do kill -0 $p 2>/dev/null || { log "ABORT: a $L vLLM server exited ($(grep -ihE error $OUT/logs/vllm_${L}_g*.log | tail -2 | cut -c1-300))"; exit 25; }; done
      [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: $L vLLM not ready in 30 min"; exit 25; }
      sleep 10
    done
  done; log "$L: vLLM ready (${URLS[$L]})"; done
}
hpy() {   # the harness's environment, as in rs1_prep/measure_orch_rs1.sh
  ( export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh; export DOPT_CODE=$H PYTHONPATH=$H OMP_NUM_THREADS=1
    exec setsid env $PYHOME $DOPT_PY "$@" ); }
client() {   # LINE MODEL TOKENIZER ACTOR CKPT
  local L=$1; mkdir -p ${EP[$L]}/${NAME[$L]}
  # runs in the background of start_client: exec keeps its pid, setsid makes that pid the group stop_all signals
  export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh; export DOPT_CODE=$H PYTHONPATH=$H OMP_NUM_THREADS=1
  exec setsid env $PYHOME $DOPT_PY $X/llm_seeds.py $SEEDS --problems $PF --base-url ${URLS[$L]} --model $2 --tokenizer $3 --method ${NAME[$L]} --actor-id "$4" --checkpoint "$5" \
    --concurrency $NEP --think-budget 8000 --answer-cap 1024 --max-model-len 131072 --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 \
    --no-token-ids --out ${EP[$L]} >> $OUT/logs/client_$L.log 2>&1
}
start_client() {
  case $1 in
    cs3) client cs3 sft9b_r3 $MODEL "Qwen/Qwen3.5-9B@c2022362+run3-adapter@072eadbc1d5d" "$ADAPTER sha1 072eadbc1d5d r/alpha 64 32" & ;;
    fcr1g17) client fcr1g17 rl9b $MERGED "Qwen/Qwen3.5-9B@c2022362+fcr1-step17-adapter@67fe0ef47b02(merged on the fcr1 start 'pkb1g18', $R9/merged_pkb1g18)" \
      "fcr1 step 17 (fcr1/ckpt_gpg/global_step_17/actor) (LoRA r/alpha 64 128.0, merged bf16; $MERGED)" & ;;
  esac
  CP[$1]=$!
}

LINES_=""; for L in cs3 fcr1g17; do open_eps $L > $OUT/state/open_$L.txt || LINES_="$LINES_ $L"; done
if [ -n "$LINES_" ]; then
  hpy -m dopt.solver_check $PF --per source --n 1 --out $OUT/state/T3.check.json > $OUT/logs/T3.check.log 2>&1 \
    && log "T3 solver check exact" || { log "ABORT: T3 solver check ($OUT/logs/T3.check.log)"; exit 3; }
  for L in $LINES_; do
    case $L in
      cs3) serve cs3 sft9b_r3 "0 1" --model $MODEL --served-model-name base --max-num-seqs 48 --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b_r3=$ADAPTER" ;;
      fcr1g17) serve fcr1g17 rl9b "2 3" --model $MERGED --served-model-name rl9b --max-num-seqs 64 ;;
    esac
  done
  ready
  declare -A TRY=(); T0=$(date +%s); LP=$T0
  for L in $LINES_; do TRY[$L]=1; start_client $L; log "$L: $(wc -l < $OUT/state/open_$L.txt) episodes of seeds $SEEDS start"; done
  while [ ${#CP[@]} -gt 0 ]; do
    term
    for L in "${!CP[@]}"; do
      kill -0 ${CP[$L]} 2>/dev/null && continue
      wait ${CP[$L]}; rc=$?; unset "CP[$L]"
      if open_eps $L > $OUT/state/open_$L.txt; then
        log "$L: seeds $SEEDS complete, client exit $rc, $(( $(date +%s) - T0 )) s"; stop_line $L
      else
        log "$L: client exit $rc, try ${TRY[$L]}, open: $(paste -sd';' $OUT/state/open_$L.txt | cut -c1-600)"
        mkdir -p ${EP[$L]}/${NAME[$L]}/failed_rerun
        grep ' failed: ' $OUT/state/open_$L.txt | cut -d' ' -f1 | while read -r e; do mv ${EP[$L]}/${NAME[$L]}/$e.jsonl ${EP[$L]}/${NAME[$L]}/failed_rerun/$e.jsonl.try${TRY[$L]}_${SLURM_JOB_ID:-0}; done
        [ ${TRY[$L]} -lt 3 ] || { log "ABORT: $L not complete after 3 tries"; exit 8; }
        TRY[$L]=$(( TRY[$L] + 1 )); start_client $L
      fi
    done
    if [ $(( $(date +%s) - LP )) -ge 600 ]; then
      LP=$(date +%s); log "finished: cs3 $(ls ${EP[cs3]}/${NAME[cs3]}/*.jsonl 2>/dev/null | wc -l)/$NEP, fcr1g17 $(ls ${EP[fcr1g17]}/${NAME[fcr1g17]}/*.jsonl 2>/dev/null | wc -l)/$NEP"
    fi
    sleep 10
  done
fi
# ---- replay check with the job's CPU count, score, first prompts (with the stored seeds 0-2 of both lines), md5 list, Drive
BAD=0
for L in cs3 fcr1g17; do
  V=$(dirname ${EP[$L]})
  hpy -m dopt.cli verify --episodes ${EP[$L]} --problems $PF --workers $NCPU --out $V/verify_T3.json > $OUT/logs/verify_$L.log 2>&1 || BAD=1
  hpy -m dopt.cli score --episodes ${EP[$L]} --out $V/score_T3.json >> $OUT/logs/verify_$L.log 2>&1
  log "$L verify ($NCPU workers): $(head -c 140 $V/verify_T3.json | tr -d '\n')"
done
$PY -I $X/ctx0.py ${EP[cs3]}/${NAME[cs3]} ${EP[fcr1g17]}/${NAME[fcr1g17]} $R9/rs1_prep/start_ref/cs3/T3 $R9/fcr1_eval/meas/runs/sft/episodes_T3/fcr1_qwen35_9b_g17 > $OUT/state/ctx0.txt 2>&1 \
  && CX=0 || CX=1
log "$(tail -1 $OUT/state/ctx0.txt)"
(cd $OUT && md5sum meas_cs3_T3/runs/sft/episodes_T3/${NAME[cs3]}/*.jsonl meas_fcr1g17_T3/runs/episodes_T3/${NAME[fcr1g17]}/*.jsonl) > $OUT/MD5_T3_s12-20.txt.tmp \
  && mv $OUT/MD5_T3_s12-20.txt.tmp $OUT/MD5_T3_s12-20.txt
log "md5 list: $OUT/MD5_T3_s12-20.txt ($(wc -l < $OUT/MD5_T3_s12-20.txt) episodes)"
~/bin/gbk.sh $OUT orchard/project/dopt_b1_9b/seeds_ext keep >> $TMP/backup.log 2>&1 && log "backed up to gdrive:dopt_backup/orchard/project/dopt_b1_9b/seeds_ext" \
  || log "Drive copy failed: $(tail -1 $TMP/backup.log | cut -c1-300)"
[ $CX -eq 0 ] || { log "ABORT: first prompts differ"; exit 10; }
[ $BAD -eq 0 ] || { log "ABORT: verify not clean (verify_T3.json of each line)"; exit 11; }
touch $OUT/T3_s12-20_DONE; log "END"
exit 0
