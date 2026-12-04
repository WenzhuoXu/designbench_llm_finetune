#!/bin/bash
# Small-model line (coordinator 12-03 23:35, owner "小模型那条线 用drc的gpu4先开始"): cold-start SFT of
# Qwen/Qwen3.5-9B @ c2022362 on the existing DeepSeek-V4.1-Flash teacher rows, drc GPU 4 only (never GPUs 0-3,
# never the owner's legal_helper process). Everything this job writes is under /home/wxu/dopt_9b (/storage is full).
# Stages, each skipped when its marker exists (a restart resumes; the trainer resumes from its newest checkpoint):
#   1 weights : Qwen/Qwen3.5-9B @ c2022362 -> $W/hf
#   2 rows    : rows_v4 (Drive copy of trace runs/harness/v4/rows, sha1-checked) re-rendered with the 9B tokenizer
#               and the measurement's render kwargs; rows > 65,536 tokens dropped (rerender_rows.py)
#   3 chain   : 16 rows (4 per family), 4 optimizer steps of 4 rows, adapter saves, the adapter served by vLLM as
#               LoRA, one reply through the harness (a T2 train problem with budget_B 1)
#   4 train   : the full run, cfg_sft9b.yaml (recipe_v2 values) with ONE epoch (coordinator 12-04 00:05: 184 optimizer
#               steps, warm-up ceil(5%) = 10, cosine to 0 at the end of this epoch); full checkpoint (adapter, optimizer,
#               scheduler) every 50 steps and at the end. grpo.offload_min_tokens 70000 (> the longest row, 65,038): no
#               CPU offload or sequence chunking for any row (memory only, the math is unchanged). With the threshold at
#               32k (run1e1, j2936) the GPU idled for seconds per long row while the autograd thread copied the offloaded
#               checkpoints back; peak was 41 GiB of 96
#   5 eval    : seed 0 on v4 heldout on this GPU, the SFT arm on all four families first, then the base-9B arm
#               (coordinator 12-04 00:05; seeds 1-2 only on the coordinator's order)
set -uo pipefail
W=/home/wxu/dopt_9b
C=$W/deps                                           # copies of /storage/wxu/con1/{repo_kshot2,pylib,pylib_fla}:
                                                    # con1 is in the coordinator's backup-then-remove job j2932 (12-04)
REPO=$C/repo_kshot2                                   # llm_finetune.rl_dataxp.sft_rows @ 2db800e (md5 01ae1c10)
PY=/storage/wenwenw/envs/vllm_drc/bin/python          # torch + vLLM 0.29.0 (the kshot2 training / eval env)
REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
MODEL=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/$REV
SOLV=/storage/wxu/dopt/solvers                       # harness solver bundle (env.sh: DOPT_PY, XFOIL, ...)
T2P=/storage/wxu/dopt/runs/v4_train_base/problems_train.jsonl
R=$W/rows; CH=$W/chain; RUN=$W/run1e1c; LOG=$W/LOG.txt    # run1e1c: the 1-epoch run, causal-conv1d kernel on, no CPU offload (owner 12-04 00:35)
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 TMPDIR=$W/tmp
export VLLM_CACHE_ROOT=$W/cache/vllm CUDA_CACHE_PATH=$W/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
mkdir -p $W/logs $R $CH $RUN $W/tmp $W/cache
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
gpu_free() { local u; u=$(gpu_used); while [ "${u:-99999}" -ge 5000 ]; do sleep 30; u=$(gpu_used); done; }
# the GPU 4 lock the con1/kshot jobs use: one job of ours on GPU 4 at a time
exec 9>"$W/gpu4.lock"
flock 9; log "dopt9b_sft_v2c.sh holding $W/gpu4.lock on $(hostname); GPU 4 used $(gpu_used) MiB"

# ---- 1 weights
if [ ! -s $MODEL/model.safetensors.index.json ] || [ ! -e $W/hf/WEIGHTS_OK ]; then
  log "stage 1 weights START (Qwen/Qwen3.5-9B @ $REV -> $W/hf)"
  $PY -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3.5-9B', revision='$REV', cache_dir='$W/hf/hub'))" \
    > $W/logs/download.log 2>&1 || { log "ABORT stage 1: download failed ($(tail -2 $W/logs/download.log))"; exit 21; }
  touch $W/hf/WEIGHTS_OK
  log "stage 1 weights END: $(du -shL $MODEL | cut -f1) in $MODEL"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# ---- 2 rows
if [ ! -e $R/ROWS_9B_READY ]; then
  log "stage 2 rows START"
  mkdir -p $R/src
  rclone copy gdrive:dopt_backup/trace/scratch/dopt/runs/harness/v4/rows $R/src > $W/logs/rclone_rows.log 2>&1 \
    || { log "ABORT stage 2: rclone failed"; exit 22; }
  ( cd $R/src && sha1sum -c rows.sha1 ) >> $W/logs/rclone_rows.log 2>&1 || { log "ABORT stage 2: rows_v4 sha1 mismatch"; exit 22; }
  ( export DOPT_CODE=$W/repo; source $SOLV/env.sh; export PYTHONPATH=$W/repo
    exec $DOPT_PY $W/code/rerender_rows.py $R/src/rows_v4.jsonl $MODEL $R/rows_9b.jsonl \
      --tokenizer-id Qwen/Qwen3.5-9B@c2022362 --max-tokens 65536 ) > $W/logs/rows.log 2>&1 \
    || { log "ABORT stage 2: re-render failed ($(tail -3 $W/logs/rows.log))"; exit 22; }
  sha1sum $R/rows_9b.jsonl > $R/rows_9b.sha1
  touch $R/ROWS_9B_READY
  log "stage 2 rows END: $(wc -l < $R/rows_9b.jsonl) rows, sha1 $(cut -c1-12 $R/rows_9b.sha1)"
fi

train() {   # run_dir rows_file [overrides...]
  local rd=$1 rows=$2; shift 2
  mkdir -p $rd
  PYTHONPATH=$C/pylib_cc:$C/pylib:$C/pylib_fla:$REPO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY -m torch.distributed.run --standalone --nproc_per_node 1 -m llm_finetune.rl_dataxp.sft_rows \
    --config $W/code/cfg_sft9b.yaml run_dir=$rd sft.rows_file=$rows "$@" >> $rd/trainer.log 2>&1
}

# ---- 3 chain: load, a few optimizer steps, adapter saves, vLLM LoRA reload, one harness reply
if [ ! -e $CH/CHAIN_OK ]; then
  log "stage 3 chain START"
  gpu_free
  $PY $W/code/chain_tools.py pick $R/rows_9b.jsonl 4 $CH/rows16.jsonl >> $LOG 2>&1
  train $CH/run $CH/rows16.jsonl sft.rows_per_step=4 sft.epochs=1.0 sft.save_every=2 sft.keep_adapter_every=2
  RC=$?
  grep -E "^.*(step [0-9]+/|rows checked|warm-up|SFT_ROWS)" $CH/run/trainer.log | tail -8 | tee -a $LOG
  [ $RC -eq 0 ] && [ -e $CH/run/final/adapter_model.safetensors ] || { log "ABORT stage 3: train rc=$RC"; exit 23; }
  $PY $W/code/chain_tools.py adapter $CH/run/final 2>&1 | tee -a $LOG
  sleep 10; gpu_free
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  ( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MODEL \
      --served-model-name base --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
      --gpu-memory-utilization 0.85 --max-num-seqs 8 --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
      --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b=$CH/run/final" ) > $CH/vllm.log 2>&1 &
  SP=$!
  T0=$(date +%s)
  until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
    kill -0 $SP 2>/dev/null || { log "ABORT stage 3: vLLM exited ($(grep -iE 'error' $CH/vllm.log | tail -2))"; exit 23; }
    [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT stage 3: vLLM not ready in 30 min"; kill -TERM -- -$SP; exit 23; }
    sleep 10
  done
  log "vLLM ready ($(( $(date +%s) - T0 )) s): $(curl -s http://127.0.0.1:$PORT/v1/models | tr -d '\n' | cut -c1-200)"
  $PY $W/code/chain_tools.py problem $T2P $CH/problem1.jsonl >> $LOG 2>&1
  ( export DOPT_CODE=$W/repo; source $SOLV/env.sh; export PYTHONPATH=$W/repo
    exec $DOPT_PY -m dopt.cli llm --problems $CH/problem1.jsonl --base-url http://127.0.0.1:$PORT/v1 --model sft9b \
      --tokenizer $MODEL --method chain_sft9b --actor-id "Qwen/Qwen3.5-9B@c2022362+chain-lora" --seeds 1 --concurrency 1 \
      --think-budget 8000 --answer-cap 1024 --max-model-len 131072 \
      --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --out $CH/episodes ) > $CH/client.log 2>&1
  RC=$?
  kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null
  $PY $W/code/chain_tools.py episode $CH/episodes 2>&1 | tee -a $LOG
  [ $RC -eq 0 ] || { log "ABORT stage 3: harness client rc=$RC ($(tail -3 $CH/client.log))"; exit 23; }
  rm -rf $CH/run/ckpt
  touch $CH/CHAIN_OK
  log "stage 3 chain END"
fi

# ---- infra (owner 12-04 00:35): causal-conv1d 1.7.0 built for sm_120 into $C/pylib_cc (job j2942, build_cc.sh) replaces
# the PyTorch reference conv; wait for the build, then check_cc.py (import, transformers detects it, output vs PyTorch's
# reference conv at 4k and 65k tokens); abort on any failure rather than train on the slow path
if [ ! -e $RUN/INFRA_OK ]; then
  mkdir -p $RUN
  until grep -q '^pip rc ' $W/logs/build_cc.out 2>/dev/null; do sleep 30; done
  if ! grep -q '^pip rc 0' $W/logs/build_cc.out || [ ! -d $C/pylib_cc/causal_conv1d ]; then
    log "ABORT: causal-conv1d build failed ($(grep '^pip rc' $W/logs/build_cc.out))"; exit 26
  fi
  PYTHONPATH=$C/pylib_cc:$C/pylib $PY $W/code_v2c/check_cc.py > $RUN/check_cc.log 2>&1
  RC=$?
  grep -E 'causal_conv1d|transformers is_causal|T [0-9]+:|CHECK_CC' $RUN/check_cc.log | tee -a $LOG
  [ $RC -eq 0 ] || { log "ABORT: causal-conv1d check failed (rc $RC; $RUN/check_cc.log)"; exit 26; }
  touch $RUN/INFRA_OK
fi

# ---- 4 full run
if [ ! -e $RUN/final/adapter_model.safetensors ] || [ ! -e $RUN/DONE ]; then
  sleep 10; gpu_free
  log "stage 4 train START ($(wc -l < $R/rows_9b.jsonl) rows, cfg_sft9b.yaml)"
  train $RUN $R/rows_9b.jsonl sft.epochs=1.0 grpo.offload_min_tokens=70000
  RC=$?
  log "stage 4 train END rc=$RC: $(grep 'step [0-9]*/' $RUN/trainer.log | tail -1 | cut -c1-200)"
  [ $RC -eq 0 ] && [ -e $RUN/final/adapter_model.safetensors ] || { log "ABORT stage 4"; exit 24; }
  log "adapter $RUN/final sha1 $(sha1sum < $RUN/final/adapter_model.safetensors | cut -c1-12); disk $(du -sh $W | cut -f1)"
fi

# ---- 5 evaluation (coordinator addendum 3): base Qwen3.5-9B and the SFT'd 9B on v4 heldout, on this GPU, one vLLM
# server (127.0.0.1) serving the base as "base" and the adapter as the LoRA module "sft9b"; seed 0 of both arms
# first (SFT arm, then base arm), seed 0 only; per-decision checkpoints, restartable.
if [ ! -e $W/meas/EVAL_DONE ]; then
  sleep 10; gpu_free
  log "stage 5 evaluation START (adapter $RUN/final)"
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  ( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MODEL \
      --served-model-name base --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
      --gpu-memory-utilization 0.90 --max-num-seqs ${EVAL_SEQS:-48} --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"video":0}' \
      --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b=$RUN/final" ) > $W/logs/vllm_eval.log 2>&1 &
  SP=$!
  trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
  T0=$(date +%s)
  until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"sft9b"'; do
    kill -0 $SP 2>/dev/null || { log "ABORT stage 5: vLLM exited ($(grep -iE 'error' $W/logs/vllm_eval.log | tail -2))"; exit 25; }
    [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT stage 5: vLLM not ready in 30 min"; exit 25; }
    sleep 10
  done
  log "eval vLLM ready ($(( $(date +%s) - T0 )) s); $(grep -E 'KV cache|Maximum concurrency' $W/logs/vllm_eval.log | tail -2 | tr '\n' ' ' | cut -c1-200)"
  RC=0
  for A in sft base; do
    URLS=http://127.0.0.1:$PORT/v1 ADAPTER=$RUN/final CONC=${EVAL_CONC:-10} SEED_PHASES=1 ARMS=$A \
      bash $W/code_meas/dopt9b_measure.sh >> $W/logs/measure.log 2>&1 || RC=$?
    log "stage 5: arm $A seed 0 finished (rc $RC): $(grep -E 'TABLE|done' $W/meas/LOG.txt | tail -1 | cut -c1-160)"
  done
  kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null
  [ $RC -eq 0 ] && touch $W/meas/EVAL_DONE
  log "stage 5 evaluation END rc=$RC ($(tail -1 $W/meas/LOG.txt | cut -c1-200))"
fi
log "dopt9b_sft_v2c.sh done"
