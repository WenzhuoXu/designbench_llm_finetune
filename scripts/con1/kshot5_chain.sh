#!/bin/bash
# kshot5-reader's one measurement (coordinator's build order 12-02), after the RL run is over (a final RUN/STOP):
# phase-0 SIB, 480 questions, T 0: the final adapter (the last update with DONE) thinks up to 8000 tokens, the think is
# closed, and the frozen kshot2 adapter writes the answer (think_client --model kshot5 --answer-model reader; one vLLM
# server, TP 4, CUDA graphs on, fusion passes off, prefix caching, exactly two adapters, max_loras 2); scored by
# phase0_score.py as kshot2's (NOSIB = the base's). Pass: trained-family SIB >= .877 with >= 400 of 480 thinks at the
# 8000-token budget; within +-.024 of .853: no gain. A finished stage is skipped on a restart (answers kept: scoring
# only). Exit 0 when the report exists.
set -uo pipefail
W=/project/community/wxu2; R=$W/kshot5; REPO=$W/repo_kshot5; SC=$REPO/scripts/con1
E=$W/xfer_orchard/eval; PY=$W/envs/kshot/bin/python; VLLM=$W/envs/kshot/bin/vllm
MODEL=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
K2=$W/kshot3/xfer/static/kshot2_final; LOG=$R/LOG.txt; J=${SLURM_JOB_ID:-x}; S=/tmp/wxu2_kshot5m_$J; D=$R/eval_k5
mkdir -p $R/logs $S $D
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=$W/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 TMPDIR=$S VLLM_CACHE_ROOT=$S/vllm TRITON_CACHE_DIR=$S/triton
export TORCHINDUCTOR_CACHE_DIR=$S/inductor CUDA_CACHE_PATH=$S/nv VLLM_NO_USAGE_STATS=1 PYTHONPATH=$REPO
NV=/usr/local/cuda-13.0; [ -x $NV/bin/nvcc ] || NV=$W/envs/kshot/lib/python3.12/site-packages/nvidia/cu13
export PATH=$W/envs/kshot/bin:$NV/bin:$PATH CUDA_HOME=$NV FLASHINFER_WORKSPACE_BASE=$W/cache/flashinfer
export VLLM_ALLREDUCE_USE_FLASHINFER=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export CUDA_VISIBLE_DEVICES=0,1,2,3
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
gpus_free() {
  for _ in $(seq 60); do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 2000 {b=1} END {exit b}' && return 0
    sleep 10
  done
  log "measurement: GPUs still in use after 10 min: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
  return 1
}
SP=""
stop_server() { [ -n "$SP" ] || return 0; kill -TERM -- -$SP 2>/dev/null; sleep 20; kill -KILL -- -$SP 2>/dev/null; SP=""; }
trap stop_server EXIT
start_server() {                                   # start_server ADAPTER LOGFILE [--enforce-eager]
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  setsid $VLLM serve $MODEL --served-model-name base --host 127.0.0.1 --port $PORT --dtype bfloat16 \
    --tensor-parallel-size 4 --max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 256 \
    --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
    --compilation-config '{"pass_config":{"fuse_allreduce_rms":false,"enable_sp":false,"fuse_gemm_comms":false}}' \
    --enable-lora --max-lora-rank 64 --max-loras 2 --lora-modules "kshot5=$1" "reader=$K2" ${3:-} >> $2 2>&1 &
  SP=$!
  local T0=$(date +%s)
  until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
    kill -0 $SP 2>/dev/null || { SP=""; return 1; }
    [ $(( $(date +%s) - T0 )) -lt 3600 ] || { stop_server; return 1; }
    sleep 10
  done
  log "  server ready after $(( $(date +%s) - T0 )) s (${3:-CUDA graphs on})"
}
sib_of() { awk -F'|' -v g="$2" '$1 ~ "^group "g {split($2, v, " "); print v[3]; exit}' $1; }

if ! { [ -e $R/STOP ] && grep -qE "^(stop rule|time:)" $R/STOP; }; then
  log "measurement: the RL run is not over (no final RUN/STOP): nothing started"; exit 3
fi
if [ -s $D/score_report.txt ]; then log "kshot5 measurement: report exists ($D), skipped"; exit 0; fi
if [ ! -s $D/FINAL ]; then
  U=$(for d in $(ls -d $R/upd_[0-9][0-9][0-9][0-9] 2>/dev/null | sort -r); do
        [ -e $d/DONE ] && [ -s $d/adapter/adapter_model.safetensors ] && { echo $d; break; }; done)
  [ -n "$U" ] || { log "measurement ABORT: no finished update"; exit 4; }
  echo $U/adapter > $D/FINAL
fi
A=$(cat $D/FINAL)
log "kshot5 measurement START (phase-0 SIB, 480 questions, policy $A sha1 $(sha1sum < $A/adapter_model.safetensors | cut -c1-12) thinks, reader kshot2 answers; RL: $(cat $R/STOP))"
if [ -s $D/preds_sib.jsonl ] && grep -q "^THINK_CLIENT_DONE kshot5_sib 480 " $D/client.log 2>/dev/null; then
  log "  answers exist ($(tail -1 $D/client.log | cut -c1-120)): scoring only"
else
  gpus_free || exit 7
  if ! start_server $A $D/vllm.log; then
    log "  graph engine did not start ($(grep -E 'Error|error' $D/vllm.log | tail -1 | cut -c1-200)): starting eager"
    gpus_free || exit 7
    start_server $A $D/vllm_eager.log --enforce-eager || { log "kshot5 measurement ABORT: no server"; exit 5; }
  fi
  CON1_DIR=$SC $PY $SC/think_client.py --queries $E/queries_sib.jsonl --tokenizer $MODEL \
    --base-url "http://127.0.0.1:$PORT/v1" --model kshot5 --answer-model reader --no-defined-terms --target dir \
    --named-metrics --budget 8000 --answer-tokens 1024 --label kshot5_sib --workers 256 --out $D/preds_sib.jsonl \
    > $D/client.log 2>&1
  RC=$?
  stop_server
  log "  answers rc=$RC: $(tail -1 $D/client.log | cut -c1-200) | lines $(wc -l < $D/preds_sib.jsonl)"
  [ $RC -eq 0 ] || { log "kshot5 measurement ABORT: client rc $RC"; exit 5; }
fi
CON1_LIB=$SC OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore $PY $SC/phase0_score.py --questions $E/questions.jsonl \
  --queries $E/queries_v3_inv2cs.jsonl --states $E/test_states.jsonl.gz --sib $D/preds_sib.jsonl \
  --nosib $E/preds_sib_base.jsonl --reps $E/preds_base_v3_dir_8k_rep_drc.jsonl $E/preds_base_v3_dir_8k_rep.jsonl \
  --subset $E/subset_300.tsv --boot 2000 --out $D/score_report.txt.tmp > $D/score.log 2>&1 \
  && mv $D/score_report.txt.tmp $D/score_report.txt
[ -s $D/score_report.txt ] || { log "kshot5 measurement ABORT: score failed ($(tail -1 $D/score.log | cut -c1-200))"; exit 5; }
TE=$($PY -c "
import collections, json, sys
c = collections.Counter(json.loads(l).get('think_end') for l in open(sys.argv[1]) if l.strip())
print(dict(c))" $D/preds_sib.jsonl)
NB=$($PY -c "
import json, sys
print(sum(1 for l in open(sys.argv[1]) if l.strip() and json.loads(l).get('think_end') == 'budget'))" $D/preds_sib.jsonl)
V=$(sib_of $D/score_report.txt trained)
log "kshot5 measurement END: SIB accuracy, headline lines: trained $V | never-trained $(sib_of $D/score_report.txt never-trained) | molopt $(sib_of $D/score_report.txt molopt) | think_end $TE (budget $NB of 480) | $(grep -m1 -E '^ +group trained +SIB-NOSIB' $D/score_report.txt | sed -E 's/ +/ /g' | cut -c1-120)"
log "kshot5 against the lines: pass needs trained >= .877 and >= 400 budget thinks (trained $V, budget $NB); no gain when within +-.024 of .853"
exit 0
