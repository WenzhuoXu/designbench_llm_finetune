#!/bin/bash
# kshot3 (coordinator's build order 12-01): stage-2 RL from the kshot2 adapter on drc GPU 4, under con1/arm/gpu4.lock
# for the whole run. Per update U (resumable: an update dir with DONE is skipped):
#   1. prompts: kshot3_build.py --select (32 per update by family quota) -> upd_U/prompts.jsonl
#   2. rollouts: kshot3_rollout.py (offline vLLM, the current adapter as LoRA, 8 samples per prompt, T 1, top_p 1, top_k
#      off, 8k think with forced close from token ids, 1,024 answer tokens, vLLM log-probs kept) -> upd_U/rollouts.jsonl
#   3. score: kshot3_score.py (lib_v9 reader, line + sample advantages) -> upd_U/samples.jsonl, upd_U/stats.json
#      stop rules: update 1 with a mixed (prompt, line) group share < .25 (no signal); any update with an unparseable
#      share > .10. Checked on the update's own rollouts, before its training.
#   4. train: kshot3_update.py (one update, IS-weighted, AdamW lr 2e-5 constant) -> upd_U/adapter, upd_U/optimizer.pt
# Until HOURS (default 24) since the run's start (kept in t_start; an update is not begun when the last one's duration
# would end past it). Disk (/storage ~25 GB free at the start): an update's optimizer state is removed once the next
# update has saved its own; adapters kept for the last 3 updates and every 4th.
# Then the one measurement: the phase-0 SIB eval (480 questions, T 0, xhigh, 8k, think_client lib_v9 as kshot2) with
# the final adapter, scored against the base's SIB answers and against kshot2's.
# Stage start / end lines in $K3/LOG.txt. Copy of drc /storage/wxu/con1/kshot3/run.sh.
set -uo pipefail
C=/storage/wxu/con1; K3=$C/kshot3; REPO=$C/repo_kshot3; A=$C/arm; P0=$C/phase0; L9=$C/full_eval/lib_v9
PY=/storage/wenwenw/envs/vllm_drc/bin/python; CPY=/home/wxu/corpus_env/bin/python
MODEL=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
INIT=$C/kshot2/run1/final; LOG=$K3/LOG.txt; HOURS=${HOURS:-24}; SC=$REPO/scripts/con1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-4} OMP_NUM_THREADS=4 TMPDIR=$C/tmp
export HF_HOME=/storage/wxu/huggingface HF_HUB_CACHE=/storage/wxu/huggingface/hub HF_HUB_DISABLE_XET=1
export VLLM_CACHE_ROOT=$C/cache/vllm CUDA_CACHE_PATH=$C/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=$C/cache/triton TORCHINDUCTOR_CACHE_DIR=$C/cache/inductor
mkdir -p $K3/logs $TMPDIR
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
gpu_free() {
  read -r USED <<< "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader,nounits)"
  while [ "${USED:-99999}" -ge 5000 ]; do sleep 30; read -r USED <<< "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader,nounits)"; done
}
ud() { printf "%s/upd_%04d" $K3 $1; }
exec 9>"$A/gpu4.lock"
flock 9; log "run.sh holding $A/gpu4.lock (repo $(cat $REPO/GIT_COMMIT), HOURS=$HOURS)"
[ -s $K3/t_start ] || date +%s > $K3/t_start
T_START=$(cat $K3/t_start); LAST_MIN=0
U=1; while [ -e "$(ud $U)/DONE" ]; do U=$((U + 1)); done
[ $U -gt 1 ] && log "resuming at update $U"
STOP=""
while true; do
  NOW=$(date +%s); EL=$(( NOW - T_START ))
  if [ $U -gt 1 ] && [ $(( EL + LAST_MIN * 60 )) -gt $(( HOURS * 3600 )) ]; then
    STOP="time: $(( EL / 60 )) min elapsed, the last update took $LAST_MIN min"; break
  fi
  D=$(ud $U); mkdir -p $D; T0=$(date +%s)
  if [ $U -eq 1 ]; then AIN=$INIT; OIN=""; else AIN=$(ud $((U - 1)))/adapter; OIN="--opt-in $(ud $((U - 1)))/optimizer.pt"; fi
  log "update $U START (adapter in $AIN)"
  $CPY $SC/kshot3_build.py --select $K3/pool/pool.jsonl --update $U --out $D/prompts.jsonl > $D/select.log 2>&1 \
    || { STOP="prompt pool: $(tail -1 $D/select.log)"; break; }
  if [ ! -e $D/rollouts.done ]; then
    gpu_free
    $PY $SC/kshot3_rollout.py --prompts $D/prompts.jsonl --model $MODEL --adapter $AIN --out $D/rollouts.jsonl \
      --seed $U > $D/rollout.log 2>&1 || { STOP="rollout failed: $(tail -3 $D/rollout.log | tr '\n' ' ')"; break; }
    touch $D/rollouts.done
  fi
  log "update $U rollouts: $(grep '^ROLLOUT' $D/rollout.log | cut -c1-220)"
  CON1_LIB=$L9 $PY $SC/kshot3_score.py --prompts $D/prompts.jsonl --rollouts $D/rollouts.jsonl --model $MODEL \
    --out $D/samples.jsonl --stats $D/stats.json > $D/score.log 2>&1 || { STOP="score failed: $(tail -3 $D/score.log | tr '\n' ' ')"; break; }
  log "update $U score: $(grep '^SCORE' $D/score.log)"
  RULE=$($CPY -c "
import json; s = json.load(open('$D/stats.json'))
if $U == 1 and s['mixed_group_share'] < 0.25: print('no signal: mixed group share %.3f < .25 after update 1' % s['mixed_group_share'])
elif s['unparseable_share'] > 0.10: print('unparseable share %.3f > .10' % s['unparseable_share'])
")
  [ -n "$RULE" ] && { STOP="stop rule at update $U: $RULE"; break; }
  gpu_free
  PYTHONPATH=$C/pylib:$C/pylib_fla:$REPO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run \
    --standalone --nproc_per_node 1 $SC/kshot3_update.py --config $REPO/configs/rl/kshot3_drc.yaml \
    --samples $D/samples.jsonl --adapter-in $AIN $OIN --out $D > $D/update.log 2>&1 \
    || { STOP="update failed: $(grep -E 'Error|error' $D/update.log | tail -2 | tr '\n' ' ')"; break; }
  [ -e $D/adapter/adapter_model.safetensors ] && [ -e $D/optimizer.pt ] || { STOP="update $U saved no adapter / optimizer"; break; }
  touch $D/DONE
  LAST_MIN=$(( ($(date +%s) - T0) / 60 ))
  log "update $U END ($LAST_MIN min): $(grep '^UPDATE' $D/update.log) | $($CPY -c "
import json; s = json.load(open('$D/stats.json'))
print('mean R %.3f | mixed %.3f | unparseable %.3f | think closed %.3f | tokens %d' % (s['mean_R_by_sample'], s['mixed_group_share'], s['unparseable_share'], s['think_closed_share'], s['completion_tokens']))")"
  # disk: the previous update's optimizer state; adapters older than 3 updates unless U-3 is a multiple of 4
  [ $U -gt 1 ] && rm -f $(ud $((U - 1)))/optimizer.pt
  OLD=$((U - 3)); if [ $OLD -ge 1 ] && [ $((OLD % 4)) -ne 0 ]; then rm -rf $(ud $OLD)/adapter; fi
  log "disk: /storage $(df -h /storage | tail -1 | awk '{print $4}') free"
  U=$((U + 1))
done
log "RL loop ended: $STOP"
LASTU=$((U - 1)); while [ $LASTU -ge 1 ] && [ ! -e "$(ud $LASTU)/DONE" ]; do LASTU=$((LASTU - 1)); done
if [ $LASTU -lt 1 ]; then log "no update completed: no final eval"; flock -u 9; echo "KSHOT3_RUN_DONE"; exit 0; fi
FINAL=$(ud $LASTU)/adapter
log "final eval START (phase-0 SIB, 480 questions, adapter of update $LASTU: $FINAL sha1 $(sha1sum < $FINAL/adapter_model.safetensors | cut -c1-12))"
gpu_free
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
CON1_DIR=$L9 PYTHONPATH=$C/pylib:$C/repo setsid $PY /storage/wenwenw/envs/vllm_drc/bin/vllm serve $MODEL \
  --served-model-name base --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 32768 \
  --gpu-memory-utilization 0.92 --max-num-seqs 48 --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
  --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "kshot3=$FINAL" > $K3/logs/vllm_eval.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { log "ABORT final eval: vLLM exited"; exit 14; }
  [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT final eval: vLLM not ready"; exit 14; }
  sleep 10
done
CON1_DIR=$L9 PYTHONPATH=$C/pylib:$C/repo $PY $L9/think_client.py --queries $P0/build/queries_sib.jsonl \
  --tokenizer $MODEL --base-url "http://127.0.0.1:$PORT/v1" --model kshot3 --no-defined-terms --target dir \
  --named-metrics --budget 8000 --answer-tokens 1024 --label kshot3_sib --workers 48 \
  --out $K3/preds_sib_kshot3.jsonl > $K3/logs/client_sib.log 2>&1
RC=$?
kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null; trap - EXIT
log "final eval END rc=$RC: $(tail -1 $K3/logs/client_sib.log) lines $(wc -l < $K3/preds_sib_kshot3.jsonl)"
flock -u 9; log "gpu4.lock released"
bash $P0/score.sh $K3/preds_sib_kshot3.jsonl $P0/preds_sib.jsonl $K3/score_vs_base.txt > $K3/logs/score_base.log 2>&1
bash $P0/score.sh $K3/preds_sib_kshot3.jsonl $C/kshot2/preds_sib_kshot2.jsonl $K3/score_vs_kshot2.txt > $K3/logs/score_k2.log 2>&1
log "score END | think_end $($CPY -c "
import json,collections; print(dict(collections.Counter(json.loads(l).get('think_end') for l in open('$K3/preds_sib_kshot3.jsonl'))))")"
echo "KSHOT3_RUN_DONE $(date '+%F %T')"
