#!/bin/bash
#SBATCH -p advanced
#SBATCH --gres=gpu:4
#SBATCH -c 64
#SBATCH --mem=600G
#SBATCH -t 1-00:00:00
#SBATCH -J kshot4_chain
# kshot4 chain on Orchard, after kshot3 (coordinator's order 12-01), on one node's 4 H100s:
#   0. kshot3 must be over (its RUN/STOP from a stop rule or the time budget); its final adapter = the adapter of the
#      last update with DONE, copied to $K4/k3_final
#   1. kshot3's one measurement: phase-0 SIB (480 questions, eval/queries_sib.jsonl) with kshot3 final served by vLLM as
#      LoRA (TP 4, CUDA graphs on, the TP fusion passes off as in kshot3's engine, max_loras 1 = the one adapter
#      served), think_client with arm D's settings (template default effort, --no-defined-terms --target dir
#      --named-metrics, budget 8000, answer 1024, T 0); scored by phase0_score.py as kshot2's (NOSIB = the base's
#      phase-0 SIB answers)
#   2. start adapter: kshot3 final if its SIB accuracy on the trained families' headline lines is >= .853, else kshot2
#      final (written to $K4/START, kept across restarts)
#  1b. R thinks generated on this node (kshot2_rthink.py, base model, TP 4, graphs on) from xfer_orchard/kshot4/
#      r_prompts.jsonl (r_prompts.sha1) into $K4/rows/r_rows.jsonl (coordinator 12-01: no waiting for inputs)
#   3. kshot4 training: kshot4_train.py, 4 ranks, pair + SIB + R rows, one pass, 16 rows per step, lr 1e-4 cosine,
#      3% warm-up
#   4. kshot4's one measurement: as 1 with kshot4 final (pass line .877 on the trained families)
# Each stage's START / END goes to $K4/LOG.txt; a stage whose output exists is skipped on a restart (think_client and
# the trainer resume). Copy of /project/community/wxu2/kshot4/chain.sh.
set -uo pipefail
W=/project/community/wxu2; K4=$W/kshot4; R3=$W/kshot3; REPO=$W/repo_kshot4; SC=$REPO/scripts/con1
X=$W/xfer_orchard; E=$X/eval; KR=$X/kshot4; PY=$W/envs/kshot/bin/python; VLLM=$W/envs/kshot/bin/vllm
MODEL=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
K2=$R3/xfer/static/kshot2_final; LOG=$K4/LOG.txt; J=${SLURM_JOB_ID:-x}; S=/tmp/wxu2_kshot4_$J
mkdir -p $K4/logs $S
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=$W/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 TMPDIR=$S VLLM_CACHE_ROOT=$S/vllm TRITON_CACHE_DIR=$S/triton
export TORCHINDUCTOR_CACHE_DIR=$S/inductor CUDA_CACHE_PATH=$S/nv VLLM_NO_USAGE_STATS=1 PYTHONPATH=$REPO
NV=/usr/local/cuda-13.0; [ -x $NV/bin/nvcc ] || NV=$W/envs/kshot/lib/python3.12/site-packages/nvidia/cu13
export PATH=$W/envs/kshot/bin:$NV/bin:$PATH CUDA_HOME=$NV FLASHINFER_WORKSPACE_BASE=$W/cache/flashinfer
export VLLM_ALLREDUCE_USE_FLASHINFER=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export CUDA_VISIBLE_DEVICES=0,1,2,3
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
gpus_free() {                                      # all four GPUs below 2 GB used, up to 10 min
  for _ in $(seq 60); do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 2000 {b=1} END {exit b}' && return 0
    sleep 10
  done
  log "GPUs still in use after 10 min: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
  return 1
}
SP=""
stop_server() {
  [ -n "$SP" ] || return 0
  kill -TERM -- -$SP 2>/dev/null; sleep 20; kill -KILL -- -$SP 2>/dev/null; SP=""
}
trap stop_server EXIT
start_server() {                                   # start_server NAME ADAPTER LOGFILE [--enforce-eager]
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  setsid $VLLM serve $MODEL --served-model-name base --host 127.0.0.1 --port $PORT --dtype bfloat16 \
    --tensor-parallel-size 4 --max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 256 \
    --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
    --compilation-config '{"pass_config":{"fuse_allreduce_rms":false,"enable_sp":false,"fuse_gemm_comms":false}}' \
    --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "$1=$2" ${4:-} >> $3 2>&1 &
  SP=$!
  local T0=$(date +%s)
  until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
    kill -0 $SP 2>/dev/null || { SP=""; return 1; }
    [ $(( $(date +%s) - T0 )) -lt 3600 ] || { stop_server; return 1; }
    sleep 10
  done
  log "  server ready after $(( $(date +%s) - T0 )) s (${4:-CUDA graphs on})"
}
sib_of() { awk -F'|' -v g="$2" '$1 ~ "^group "g {split($2, v, " "); print v[3]; exit}' $1; }
measure() {                                        # measure NAME ADAPTER DIR
  local N=$1 A=$2 D=$3
  mkdir -p $D
  if [ -s $D/score_report.txt ]; then log "$N measurement: report exists ($D), skipped"; return 0; fi
  log "$N measurement START (phase-0 SIB, 480 questions, adapter $A sha1 $(sha1sum < $A/adapter_model.safetensors | cut -c1-12))"
  if [ -s $D/preds_sib.jsonl ] && grep -q "^THINK_CLIENT_DONE ${N}_sib 480 " $D/client.log 2>/dev/null; then
    log "  answers exist ($(tail -1 $D/client.log | cut -c1-120)): scoring only"
  else
  gpus_free || return 1
  if ! start_server $N $A $D/vllm.log; then
    log "  graph engine did not start ($(grep -E 'Error|error' $D/vllm.log | tail -1 | cut -c1-200)): starting eager"
    gpus_free || return 1
    start_server $N $A $D/vllm_eager.log --enforce-eager || { log "$N measurement ABORT: no server"; return 1; }
  fi
  CON1_DIR=$SC $PY $SC/think_client.py --queries $E/queries_sib.jsonl --tokenizer $MODEL \
    --base-url "http://127.0.0.1:$PORT/v1" --model $N --no-defined-terms --target dir --named-metrics \
    --budget 8000 --answer-tokens 1024 --label ${N}_sib --workers 256 --out $D/preds_sib.jsonl > $D/client.log 2>&1
  local RC=$?
  stop_server
  log "  answers rc=$RC: $(tail -1 $D/client.log | cut -c1-200) | lines $(wc -l < $D/preds_sib.jsonl)"
  [ $RC -eq 0 ] || { log "$N measurement ABORT: client rc $RC"; return 1; }
  fi
  CON1_LIB=$SC OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore $PY $SC/phase0_score.py --questions $E/questions.jsonl \
    --queries $E/queries_v3_inv2cs.jsonl --states $E/test_states.jsonl.gz --sib $D/preds_sib.jsonl \
    --nosib $E/preds_sib_base.jsonl --reps $E/preds_base_v3_dir_8k_rep_drc.jsonl $E/preds_base_v3_dir_8k_rep.jsonl \
    --subset $E/subset_300.tsv --boot 2000 --out $D/score_report.txt.tmp > $D/score.log 2>&1 \
    && mv $D/score_report.txt.tmp $D/score_report.txt
  [ -s $D/score_report.txt ] || { log "$N measurement ABORT: score failed ($(tail -1 $D/score.log | cut -c1-200))"; return 1; }
  local TE=$($PY -c "
import collections, json, sys
c = collections.Counter(json.loads(l).get('think_end') for l in open(sys.argv[1]) if l.strip())
print(dict(c))" $D/preds_sib.jsonl)
  log "$N measurement END: SIB accuracy, headline lines: trained $(sib_of $D/score_report.txt trained) | never-trained" \
      "$(sib_of $D/score_report.txt never-trained) | molopt $(sib_of $D/score_report.txt molopt) | think_end $TE" \
      "| $(grep -m1 -E '^ +group trained +SIB-NOSIB' $D/score_report.txt | sed -E 's/ +/ /g' | cut -c1-120)"
}

log "chain START job $J on $(hostname) (repo $(cat $REPO/GIT_COMMIT))"
# 0. kshot3 over, its final adapter
if ! { [ -e $R3/STOP ] && grep -qE "^(stop rule|time:)" $R3/STOP; }; then
  log "chain: kshot3 is not over (no final RUN/STOP): nothing started"; exit 3
fi
if [ ! -e $K4/k3_final/adapter_model.safetensors ]; then
  U=$(for d in $(ls -d $R3/upd_[0-9][0-9][0-9][0-9] 2>/dev/null | sort -r); do
        [ -e $d/DONE ] && [ -e $d/adapter/adapter_model.safetensors ] && { echo $d; break; }; done)
  [ -n "$U" ] || { log "chain ABORT: no finished kshot3 update"; exit 4; }
  mkdir -p $K4/k3_final.tmp && cp $U/adapter/adapter_config.json $U/adapter/adapter_model.safetensors $K4/k3_final.tmp/ \
    && echo "$U" > $K4/k3_final.tmp/FROM && mv $K4/k3_final.tmp $K4/k3_final
  log "kshot3 over ($(cat $R3/STOP)); final = $U"
fi
# 1. kshot3's measurement
measure kshot3 $K4/k3_final $K4/eval_k3 || exit 5
# 1b. R thinks on this node: the base model's own think samples on the 1,800 R prompts (kshot2_rthink.py's sampling:
#     T 1.0, top_k 20, top_p .95, <= 2,048 think tokens, stop at </think>, a seed per sid; offline engine TP 4, CUDA
#     graphs on, fusion passes off, 256 sequences at once)
RR=$K4/rows/r_rows.jsonl
if [ ! -s $RR ]; then
  (cd $KR && sha1sum -c --quiet r_prompts.sha1) || { log "chain ABORT: $KR/r_prompts.jsonl missing or its sha1 differs"; exit 6; }
  mkdir -p $K4/rows
  gpus_free || exit 7
  log "R thinks START ($(wc -l < $KR/r_prompts.jsonl) prompts, base model, TP 4)"
  setsid $PY $SC/kshot2_rthink.py --prompts $KR/r_prompts.jsonl --model $MODEL --out $RR.tmp --tp 4 --no-tp-fusion \
    --max-num-seqs 256 --gpu-memory-utilization 0.90 >> $K4/logs/rthink_$J.log 2>&1 &
  RT=$!; wait $RT; RC=$?
  kill -KILL -- -$RT 2>/dev/null; sleep 10
  if [ $RC -eq 0 ] && grep -q KSHOT2_RTHINK_DONE $K4/logs/rthink_$J.log; then mv $RR.tmp $RR; fi
  log "R thinks END rc=$RC: $(grep '^R rows' $K4/logs/rthink_$J.log | tail -1) | r_rows sha1 $([ -s $RR ] && sha1sum < $RR | cut -c1-12)"
  [ -s $RR ] || { log "chain ABORT: R thinks ($(grep -E 'Error|error' $K4/logs/rthink_$J.log | tail -1 | cut -c1-200))"; exit 6; }
fi
# 2. start adapter
if [ ! -s $K4/START ]; then
  V=$(sib_of $K4/eval_k3/score_report.txt trained)
  [ -n "$V" ] || { log "chain ABORT: no trained-family SIB accuracy in $K4/eval_k3/score_report.txt"; exit 5; }
  if $PY -c "import sys; sys.exit(0 if float('$V') >= 0.853 else 1)"; then echo $K4/k3_final > $K4/START; else echo $K2 > $K4/START; fi
  log "start adapter: $(cat $K4/START) (kshot3 final SIB trained $V vs .853)"
fi
START=$(cat $K4/START)
# 3. kshot4 training
RUN=$K4/run1
if [ ! -e $RUN/DONE ]; then
  gpus_free || exit 7
  log "kshot4 train START (init $START; rows: pair $(wc -l < $KR/pair_rows.jsonl), SIB $(wc -l < $KR/sib_rows.jsonl), R $(wc -l < $RR))"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_NVLS_ENABLE=0 $PY -m torch.distributed.run --standalone \
    --nproc_per_node 4 $SC/kshot4_train.py --config $REPO/configs/rl/kshot2_drc.yaml --model $MODEL \
    --init-adapter $START --rows $KR/pair_rows.jsonl $KR/sib_rows.jsonl $RR --run-dir $RUN \
    >> $K4/logs/train_$J.log 2>&1
  RC=$?
  log "kshot4 train END rc=$RC: $(grep -E '^[0-9-]+ [0-9:]+ (step|KSHOT4)' $RUN/LOG.txt 2>/dev/null | tail -1 | cut -c1-220)"
  [ $RC -eq 0 ] && [ -e $RUN/DONE ] || { log "chain ABORT: training ($(grep -E 'Error|error' $K4/logs/train_$J.log | tail -1 | cut -c1-200))"; exit 8; }
  sleep 20
fi
# 4. kshot4's measurement
measure kshot4 $RUN/final $K4/eval_k4 || exit 9
log "chain END: kshot4 SIB trained $(sib_of $K4/eval_k4/score_report.txt trained) (pass line .877), start adapter $START"
