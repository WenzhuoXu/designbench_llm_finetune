#!/bin/bash
# 9B SFT round 2 (owner 12-04 10:05, coordinator): continue from the round-1 adapter run1e1c/final (weights loaded as
# policy.init_adapter, AdamW restarted) on ALL eligible rows of the 200 Flash v4 train episodes (rows_v4 rules without
# the 750-per-family cap, 9B tokenizer, rows over 65,536 tokens dropped: rows_r2/rows_r2.jsonl from build_rows_r2.sh +
# count_r2.py), one pass, same LoRA (r 64, alpha 32, the adapter's own config), 16 rows per optimizer step, per-row
# mean NLL over the target, no truncation; same infra as round 1 (causal-conv1d kernel for sm_120, check_cc.py before
# training, no CPU offload: grpo.offload_min_tokens 70000 > the longest row); full checkpoint every 50 steps (resumable:
# a restart of this script resumes from run2's newest checkpoint). Peak lr and warm-up: LR / WARMUP_RATIO (start report).
# drc GPU 4 only, under $W/gpu4.lock.
set -uo pipefail
W=/home/wxu/dopt_9b
C=$W/deps
REPO=$C/repo_kshot2
PY=/storage/wenwenw/envs/vllm_drc/bin/python
ROWS=$W/rows_r2/rows_r2.jsonl
INIT=$W/run1e1c/final
RUN=$W/run2; LOG=$W/LOG.txt
LR=${LR:?set LR}; WR=${WARMUP_RATIO:?set WARMUP_RATIO}
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 TMPDIR=$W/tmp
export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
mkdir -p $RUN $W/tmp
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
gpu_free() { local u; u=$(gpu_used); while [ "${u:-99999}" -ge 5000 ]; do sleep 30; u=$(gpu_used); done; }
exec 9>"$W/gpu4.lock"
flock 9; log "dopt9b_sft_r2.sh holding $W/gpu4.lock; GPU 4 used $(gpu_used) MiB"
[ -s $ROWS ] && [ -s $W/rows_r2/rows_r2.report.json ] || { log "ABORT round 2: $ROWS missing"; exit 2; }
[ -f $INIT/adapter_model.safetensors ] || { log "ABORT round 2: $INIT missing"; exit 2; }

if [ ! -e $RUN/INFRA_OK ]; then
  PYTHONPATH=$C/pylib_cc:$C/pylib $PY $W/code_v2c/check_cc.py > $RUN/check_cc.log 2>&1
  RC=$?
  grep -E 'causal_conv1d|transformers is_causal|T [0-9]+:|CHECK_CC' $RUN/check_cc.log | tee -a $LOG
  [ $RC -eq 0 ] || { log "ABORT round 2: causal-conv1d check failed (rc $RC; $RUN/check_cc.log)"; exit 26; }
  touch $RUN/INFRA_OK
fi

if [ ! -e $RUN/DONE ]; then
  sleep 10; gpu_free
  log "round 2 train START ($(wc -l < $ROWS) rows, sha1 $(sha1sum < $ROWS | cut -c1-12); init $INIT sha1 $(sha1sum < $INIT/adapter_model.safetensors | cut -c1-12); lr $LR, warmup_ratio $WR)"
  PYTHONPATH=$C/pylib_cc:$C/pylib:$C/pylib_fla:$REPO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY -m torch.distributed.run --standalone --nproc_per_node 1 -m llm_finetune.rl_dataxp.sft_rows \
    --config $W/code/cfg_sft9b.yaml run_dir=$RUN sft.rows_file=$ROWS sft.epochs=1.0 sft.lr=$LR sft.warmup_ratio=$WR \
    policy.init_adapter=$INIT grpo.kl_reference=base grpo.offload_min_tokens=70000 >> $RUN/trainer.log 2>&1
  RC=$?
  log "round 2 train END rc=$RC: $(grep 'step [0-9]*/' $RUN/trainer.log | tail -1 | cut -c1-200)"
  [ $RC -eq 0 ] && [ -e $RUN/final/adapter_model.safetensors ] || { log "ABORT round 2 train"; exit 24; }
  log "round 2 adapter $RUN/final sha1 $(sha1sum < $RUN/final/adapter_model.safetensors | cut -c1-12); disk $(du -sh $W | cut -f1)"
  touch $RUN/DONE
fi
log "dopt9b_sft_r2.sh done"
