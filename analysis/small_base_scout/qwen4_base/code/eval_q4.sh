#!/bin/bash
# Qwen4-35B-A3B-FP8 base measurement on drc GPU 4 (coordinator 12-05 afternoon, owner-approved; scope method and data).
# Runs after the 9B round-3 heldout evaluation: waits for meas_r3/EVAL_DONE (written by j3058 only on success), then
# takes $W/gpu4.lock (released by j3058 before its Drive backup) and waits for GPU 4 to be empty.
# Server: the vllm/vllm-openai:qwen4 image under bubblewrap (vllm_q4.sh), the published FP8 single-GPU recipe
# (recipes.vllm.ai, rtx_pro_6000 render) with these choices:
#   - MTP speculative decoding OFF: the 27B/9B measurements sampled without it; vLLM issue #55357 reports MTP
#     repetition collapse in thinking on SM120 for the previous Qwen line. Rejection sampling keeps the distribution in
#     theory; off removes the one SM120-specific risk to the quality reading, at ~1 h more wall time.
#   - KV cache fp8 (not the recipe's nvfp4): QSA NVFP4 was gated off for compute capability 12.0 upstream (PR #72026)
#     and issue #72074 reports an illegal memory access in qsa_select_paged_decode on sm_120 with NVFP4; fp8 KV is the
#     5090 recipe default (PR #71847) and served on an RTX PRO 6000 slice (PR #72026 comment). Indexer KV fp8 as recipe.
#   - max-num-seqs 48 (40 episodes run at once; vLLM's 1024 default exceeds the linear-attention cache blocks),
#     max-model-len 131072 (the harness's), gpu-memory-utilization 0.85, prefix caching on, Python frontend
#     (VLLM_USE_RUST_FRONTEND=0: the harness's /v1/completions token-id requests are known to work there).
#   - the n-gram (PLE) table stays where vLLM puts it by default for FP8 (pinned host RAM, 20.5 GB).
#   Fallbacks if the server does not come up: kv auto (bf16), then kv auto + enforce-eager; each failure is logged.
# Measurement: code/measure_q4.sh (one arm, CONC 10 per family), then the table; Drive backup after the GPU is freed.
set -uo pipefail
W=/home/wxu/dopt_9b; Q=/storage/wxu/qwen4; LOG=$W/LOG.txt
SNAP=/storage/wxu/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c
M=$Q/meas_q4
mkdir -p $Q/logs $M
log() { echo "$(date '+%F %T') [q4] $*" | tee -a $LOG >> $Q/logs/eval_q4.log; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
gpu_free() { local u; u=$(gpu_used); while [ "${u:-99999}" -ge 5000 ]; do sleep 30; u=$(gpu_used); done; }
[ -s $SNAP/model.safetensors.index.json ] || { log "ABORT: snapshot missing"; exit 2; }
NSH=$(python3 -c "import json; print(len(set(json.load(open('$SNAP/model.safetensors.index.json'))['weight_map'].values())))")
HAVE=$(ls $SNAP/*.safetensors 2>/dev/null | wc -l)
log "waiting for meas_r3/EVAL_DONE (weights: $HAVE of $NSH shards present)"
until [ -e $W/meas_r3/EVAL_DONE ]; do sleep 120; done
HAVE=$(ls $SNAP/*.safetensors 2>/dev/null | wc -l)
[ "$HAVE" -ge "$NSH" ] || { log "ABORT: only $HAVE of $NSH weight shards present"; exit 3; }
exec 9>"$W/gpu4.lock"
flock 9; sleep 10; gpu_free
log "holding $W/gpu4.lock; host RAM available $(free -g | awk '/Mem:/{print $7}') GiB"
PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
COMMON=(--served-model-name qwen4 --host 127.0.0.1 --port $PORT --trust-remote-code --max-model-len 131072
        --max-num-seqs 48 --gpu-memory-utilization 0.85 --enable-prefix-caching --disable-flashinfer-autotune
        --attention-config.indexer_kv_dtype fp8 --reasoning-parser qwen4 --limit-mm-per-prompt '{"image":0,"video":0}')
ATTEMPTS=("--kv-cache-dtype fp8" "--kv-cache-dtype auto" "--kv-cache-dtype auto --enforce-eager")
SP=; READY=
for i in "${!ATTEMPTS[@]}"; do
  A=${ATTEMPTS[$i]}; VL=$Q/logs/vllm_q4_try$i.log
  log "vLLM start (try $i: $A)"
  ( exec setsid bash $Q/code/vllm_q4.sh vllm serve $SNAP "${COMMON[@]}" $A ) > $VL 2>&1 &
  SP=$!
  T0=$(date +%s)
  while :; do
    if curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"qwen4"'; then READY=1; break; fi
    kill -0 $SP 2>/dev/null || { log "try $i: vLLM exited ($(grep -iE 'error|exception' $VL | grep -v -i warn | tail -3 | cut -c1-300 | tr '\n' ' '))"; break; }
    [ $(( $(date +%s) - T0 )) -lt 2700 ] || { log "try $i: not ready in 45 min"; break; }
    sleep 15
  done
  [ -n "$READY" ] && break
  kill -TERM -- -$SP 2>/dev/null; sleep 20; kill -KILL -- -$SP 2>/dev/null; sleep 10; gpu_free
done
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
if [ -z "$READY" ]; then log "ABORT: Qwen4 could not be served (logs $Q/logs/vllm_q4_try*.log)"; exit 25; fi
log "vLLM ready (try $i: $A; $(( $(date +%s) - T0 )) s; $(grep -E 'Available KV cache memory|Maximum concurrency|GPU KV cache size|Mamba' $VL | tail -3 | cut -c1-160 | tr '\n' ' '))"
SM=$(cd $Q && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$Q/repo_q4:$Q/pylib DOPT_TRUST_REMOTE_CODE=1 timeout 900 /storage/wxu/dopt/solvers/py/bin/python scripts/smoke.py http://127.0.0.1:$PORT $SNAP 2>&1 | grep -E "^smoke|Error" | tail -2)
log "$SM"
echo "$A" > $M/SERVER_FLAGS.txt; printf '%s\n' "${COMMON[@]}" >> $M/SERVER_FLAGS.txt
URLS=http://127.0.0.1:$PORT/v1 CONC=10 SEED_PHASES=1 NO_BACKUP=1 bash $Q/code/measure_q4.sh >> $Q/logs/measure_q4.log 2>&1
RC=$?
kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null
[ $RC -eq 0 ] && touch $M/EVAL_DONE
log "Qwen4 eval END rc=$RC ($(grep -E 'TABLE|done' $M/LOG.txt | tail -1 | cut -c1-160))"
exec 9>&-                                       # GPU 4 free; the backup runs on the CPU
cp $Q/logs/vllm_q4_try*.log $Q/logs/eval_q4.log $M/logs/ 2>/dev/null
~/bin/gbk.sh $M drc/storage/qwen4/meas_q4 keep >> $Q/logs/backup_meas_q4.log 2>&1 && log "meas_q4 backed up"
