#!/bin/bash
# Job 4 (review 12-29, TASKS_round4.md): four stored checkpoints on 24 T4 training boards of pool_pkb1, seeds 0-2,
# 40 counted calls, drc GPU 4, in this order: fcr1g17, mpr1 step 72, cs3, base 27B.
# Client: done_c2's measure_seeds.sh unchanged (harness pkb1/harness_rs1 = 55159df, think 8000, answer cap 1024,
# T 1.0, top-p .95, top-k 20, presence 1.5, verify + score), problem file = job4 run file (build_boards.py).
# Serving as each line's own held-out reading:
#   fcr1g17  merged bf16 (done_c2/models/merged_fcr1g17), served rl9b, gpu-mem .90, max-num-seqs 64
#   mpr1     merged_fcr1g17 + LoRA module rl9b = mpr1_eval/adapter_step72 (sha1 74a5d64737a8), --enable-lora
#            --max-lora-rank 64, no merge, served base name start9b, gpu-mem .90, max-num-seqs 64 (Orchard 12-26 flags)
#   cs3      base Qwen3.5-9B c2022362 + run3/final (sha1 072eadbc1d5d) as LoRA sft9b_r3, gpu-mem .75, max-num-seqs 48
#   base27b  Qwen3.8-27B 1d4bf0f2, served rl9b, gpu-mem .90, max-num-seqs 64
# A failed footer is moved aside and the line rerun (resume skips finished episodes), at most 3 tries.
set -uo pipefail
W=/home/wxu/dopt_9b; D=/storage/wxu/done_c2; C=$D/code; J=$D/rev1229/job4
PY=/storage/wenwenw/envs/vllm_drc/bin/python
BASE9=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
B27=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
MERGED=$D/models/merged_fcr1g17; ADP_CS3=$W/run3/final; ADP_MPR=$J/mpr1_adapter_step72
PF=$J/data/T4train24_run.jsonl
LOG=$J/RUN_LOG.txt
mkdir -p $J/logs $J/tmp $D/cache
log() { echo "$(date '+%F %T') [job4] $*" | tee -a $LOG; }
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8
export TMPDIR=$J/tmp VLLM_CACHE_ROOT=$D/cache/vllm CUDA_CACHE_PATH=$D/cache/nv VLLM_NO_USAGE_STATS=1
export VLLM_USE_FLASHINFER_SAMPLER=0 TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
export XDG_CACHE_HOME=$D/cache/xdg FLASHINFER_WORKSPACE_BASE=$D/cache/flashinfer
case "$(nvidia-smi -i 4 --query-gpu=name --format=csv,noheader)" in *"RTX PRO 6000"*) ;; *) log "ABORT: GPU 4 name"; exit 2 ;; esac
[ "$(sha1sum < $ADP_CS3/adapter_model.safetensors | cut -c1-12)" = 072eadbc1d5d ] || { log "ABORT: run3/final sha1"; exit 4; }
[ -f $MERGED/.md5ok ] && [ -s $MERGED/MERGE.json ] || { log "ABORT: $MERGED incomplete"; exit 4; }
[ -s $B27/config.json ] || { log "ABORT: 27B snapshot missing"; exit 4; }
[ "$(sha256sum < $PF | cut -c1-8)" = "${PF_SHA:?}" ] || { log "ABORT: run file sha256"; exit 4; }
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1; HPY=$DOPT_PY

exec 9>$W/gpu4.lock; flock -n 9 || { log "ABORT: gpu4.lock held"; exit 2; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
SP=""
stop_srv() { [ -n "$SP" ] && { kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null; }; SP=""; }
trap 'stop_srv' EXIT
trap 'log "TERM: stopped (a rerun resumes from the checkpoints)"; exit 75' TERM INT
start_srv() {  # name served_check vllm args...
  local nm=$1 chk=$2; shift 2
  local t0=$(date +%s); until [ "$(gpu_used)" -lt 3000 ]; do sleep 20; [ $(( $(date +%s) - t0 )) -lt 900 ] || { log "ABORT: GPU 4 not free ($(gpu_used) MiB)"; exit 2; }; done
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  ( unset PYTHONPATH LD_LIBRARY_PATH; export PATH=$(dirname $PY):$PATH
    exec setsid $PY -m vllm.entrypoints.openai.api_server --host 127.0.0.1 --port $PORT --dtype bfloat16 \
      --max-model-len 131072 --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' "$@" ) > $J/logs/vllm_$nm.log 2>&1 &
  SP=$!; t0=$(date +%s)
  until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "\"$chk\""; do
    kill -0 $SP 2>/dev/null || { log "ABORT: vLLM $nm exited ($(grep -i error $J/logs/vllm_$nm.log | tail -2 | cut -c1-300))"; exit 25; }
    [ $(( $(date +%s) - t0 )) -lt 1800 ] || { log "ABORT: vLLM $nm not ready in 30 min"; exit 25; }
    sleep 10
  done
  log "$nm vLLM ready ($(( $(date +%s) - t0 )) s) on 127.0.0.1:$PORT; $(grep -h 'GPU KV cache size' $J/logs/vllm_$nm.log | tail -1 | sed 's/.*GPU KV/GPU KV/' | cut -c1-80)"
}
failed_aside() {
  $HPY - "$1" <<'EOF'
import glob, json, os, sys
d = sys.argv[1]; n = 0
for f in glob.glob(os.path.join(d, "*.jsonl")):
    last = open(f).read().rstrip("\n").rsplit("\n", 1)[-1]
    try:
        foot = json.loads(last)
    except Exception:
        continue
    if foot.get("type") == "footer" and foot.get("failed"):
        os.makedirs(os.path.join(d, "failed_rerun"), exist_ok=True)
        os.rename(f, os.path.join(d, "failed_rerun", os.path.basename(f) + ".%d" % os.getpid())); n += 1
print(n)
EOF
}
line() {  # name method served tokenizer actor ckpt -- vllm args
  local nm=$1 meth=$2 served=$3 tok=$4 actor=$5 ckpt=$6; shift 7
  local M=$J/meas_$nm EP=$J/meas_$nm/runs/episodes_T4/$meth try
  [ -f $J/$nm.DONE ] && { log "$nm already done"; return 0; }
  for try in 1 2 3; do
    [ -f $M/state/T4.done ] && mv $M/state/T4.done $M/state/T4.done.$(date +%s)
    start_srv $nm $served "$@"
    local t1=$(date +%s); log "$nm generating (try $try)"
    M=$M URLS=http://127.0.0.1:$PORT/v1 TOKENIZER=$tok ARM_METHOD=$meth ARM_ACTOR="$actor" ARM_CKPT="$ckpt" SERVED=$served \
      FAMS=T4 CONC=30 NS=3 PF_T4=$PF bash $C/measure_seeds.sh >> $J/logs/measure_$nm.log 2>&1
    local rc=$?; stop_srv
    local nf=$(failed_aside $EP); local ne=$(ls $EP/*__s[012].jsonl 2>/dev/null | wc -l)
    log "$nm: client+verify rc=$rc after $(( $(date +%s) - t1 )) s; episodes $ne; failed footers moved aside: $nf"
    if [ "$nf" = 0 ] && [ $rc -eq 0 ] && [ "$ne" = 72 ]; then touch $J/$nm.DONE; return 0; fi
  done
  log "ABORT: $nm not clean after 3 tries"; exit 8
}
log "start; run file $PF ($(wc -l < $PF) boards, sha256 $PF_SHA)"
line fcr1g17 fcr1_qwen35_9b_g17 rl9b $MERGED \
  "Qwen/Qwen3.5-9B@c2022362+fcr1-step17-adapter@67fe0ef47b02(merged on the fcr1 start 'pkb1g18', /project/community/wxu2/dopt_b1_9b/merged_pkb1g18)" \
  "fcr1 step 17 (fcr1/ckpt_gpg/global_step_17/actor) (LoRA r/alpha 64 128.0, merged bf16; drc copy of Orchard dopt_b1_9b/merged_fcr1g17)" -- \
  --model $MERGED --served-model-name rl9b --gpu-memory-utilization 0.90 --max-num-seqs 64
[ "$(sha1sum < $ADP_MPR/adapter_model.safetensors | cut -c1-12)" = 74a5d64737a8 ] || { log "ABORT: mpr1 adapter sha1"; exit 4; }
line mpr1 mpr1_qwen35_9b_s72 rl9b $MERGED \
  "Qwen/Qwen3.5-9B@c2022362+fcr1g17(merged)+mpr1-step72-adapter@74a5d64737a8(served unmerged)" \
  "mpr1 step 72 (mpr1/ckpt_mpr/global_step_72/actor -> mpr1_eval/adapter_step72, LoRA r/alpha 64 128) as a vLLM LoRA module on merged_fcr1g17, no merge" -- \
  --model $MERGED --served-model-name start9b --gpu-memory-utilization 0.90 --max-num-seqs 64 \
  --enable-lora --max-lora-rank 64 --lora-modules "rl9b=$ADP_MPR"
line cs3 cs3_qwen35_9b sft9b_r3 $BASE9 \
  "Qwen/Qwen3.5-9B@c2022362+run3-final-adapter@072eadbc1d5d" \
  "cs3: base Qwen3.5-9B + run3/final LoRA (sha1 072eadbc1d5d) as vLLM LoRA module sft9b_r3" -- \
  --model $BASE9 --served-model-name base --gpu-memory-utilization 0.75 --max-num-seqs 48 \
  --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b_r3=$ADP_CS3"
line base27b base_qwen38 rl9b $B27 "Qwen/Qwen3.8-27B@1d4bf0f2" "base model, no adapter ($B27)" -- \
  --model $B27 --served-model-name rl9b --gpu-memory-utilization 0.90 --max-num-seqs 64
touch $J/ALL_DONE
log "END"
