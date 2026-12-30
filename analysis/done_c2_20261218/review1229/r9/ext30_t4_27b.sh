#!/bin/bash
# Review 12-29 round 9, Task 9.7 as amended by round 9d (RULINGS_round9d.md Rulings 1-2; TASKS_round9.md Task 9.7): base 27B ONLY,
# seeds 0-2, on the first 30 admitted boards of the T4 held-out extension (T4_heldout_ext_30.jsonl, md5 63a77072), drc GPU 4,
# right behind Task 8.11 (Task 9.6). The fcr1g17 and cs3 lines moved to the Orchard stage 98zz_zl3ext30_9b.
# This file is ext30_t4_baselines.sh with the fcr1g17 and cs3 lines and their input checks removed; everything else is unchanged:
# client done_c2 measure_seeds.sh unchanged (harness pkb1/harness_rs1 = 55159df, think budget 8000, answer cap 1024, T 1.0,
# top-p .95, top-k 20, presence 1.5, solver check + verify + score), CONC 30, 40 counted calls; serving:
#   base27b  Qwen3.8-27B 1d4bf0f2, served rl9b, gpu-mem .90, max-num-seqs 64
# Gates, in order: (1) the board file at $IN with its md5 in $IN.md5, 30 records, family T4 (passed 12-30 00:44:38);
# (2) GPU 4 free of Task 8.11: its log says "GPU 4 released" (or 8.11 ended with ABORT and its driver is gone);
# (3) gpu4.lock. A failed footer is moved aside and the line rerun (resume skips finished episodes), at most 3 tries.
# Writes rev1229/ext30/base27b.DONE, then GEN_DONE. Finishes, scores and pairs: ext30_read2.sh (CPU, nice 19).
# Usage (detached): bash ext30_t4_27b.sh
set -uo pipefail
W=/home/wxu/dopt_9b; D=/storage/wxu/done_c2; C=$D/code; X=$D/rev1229/ext30; S811=$D/seeds_ext
PY=/storage/wenwenw/envs/vllm_drc/bin/python
BASE9=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
B27=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
MERGED=$D/models/merged_fcr1g17; ADP_CS3=$W/run3/final
IN=$X/in/T4_heldout_ext_30.jsonl; PF=$X/data/T4ext30.jsonl; LOG=$X/RUN_LOG.txt
mkdir -p $X/logs $X/tmp $X/data $X/in $D/cache
log() { echo "$(date '+%F %T') [ext30 27b] $*" | tee -a $LOG; }
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8
export TMPDIR=$X/tmp VLLM_CACHE_ROOT=$D/cache/vllm CUDA_CACHE_PATH=$D/cache/nv VLLM_NO_USAGE_STATS=1
export VLLM_USE_FLASHINFER_SAMPLER=0 TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
export XDG_CACHE_HOME=$D/cache/xdg FLASHINFER_WORKSPACE_BASE=$D/cache/flashinfer
source /storage/wxu/dopt/solvers/env.sh > /dev/null 2>&1; HPY=$DOPT_PY

log "gate 1: waiting for $IN and $IN.md5"
until [ -s $IN ] && [ -s $IN.md5 ]; do sleep 120; done
sleep 30
[ "$(md5sum < $IN | cut -d' ' -f1)" = "$(cut -d' ' -f1 < $IN.md5)" ] || { log "ABORT: $IN md5 differs from $IN.md5"; exit 4; }
$HPY - $IN <<'EOF' || { log "ABORT: board file check"; exit 4; }
import json, sys
R = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
assert len(R) == 30, len(R)
assert all(r["family"] == "T4" for r in R) and len({r["problem_id"] for r in R}) == 30
assert all(r["witnesses_private"]["ordinary"] for r in R)
EOF
[ -s $PF ] || cp -p $IN $PF
cmp -s $IN $PF || { log "ABORT: $PF differs from $IN"; exit 4; }
NB=$(grep -c . $PF); NE=$((NB * 3))
log "board file $IN ($NB boards, md5 $(md5sum < $PF | cut -c1-8)); expected $NE episodes a line"

log "gate 2: waiting for Task 8.11 to release GPU 4"
until grep -q "GPU 4 released" $S811/RUN_LOG_T4_27b.txt 2>/dev/null; do
  if grep -q "ABORT" $S811/RUN_LOG_T4_27b.txt 2>/dev/null && ! pgrep -u wxu -f "seeds_ext_t4_27b.sh" > /dev/null; then
    log "Task 8.11 ended with ABORT ($(grep ABORT $S811/RUN_LOG_T4_27b.txt | tail -1)); GPU 4 is free"; break
  fi
  sleep 120
done
case "$(nvidia-smi -i 4 --query-gpu=name --format=csv,noheader)" in *"RTX PRO 6000"*) ;; *) log "ABORT: GPU 4 name"; exit 2 ;; esac
[ -s $B27/config.json ] || { log "ABORT: 27B snapshot missing"; exit 4; }

exec 9>$W/gpu4.lock; flock -w 3600 9 || { log "ABORT: gpu4.lock held for an hour"; exit 2; }
log "gate 3: gpu4.lock taken"
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
SP=""
stop_srv() { [ -n "$SP" ] && { kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null; }; SP=""; }
trap 'stop_srv' EXIT
trap 'log "TERM: stopped (a rerun resumes from the stored episodes)"; exit 75' TERM INT
start_srv() {  # name served_check vllm args...
  local nm=$1 chk=$2; shift 2
  local t0=$(date +%s); until [ "$(gpu_used)" -lt 3000 ]; do sleep 20; [ $(( $(date +%s) - t0 )) -lt 900 ] || { log "ABORT: GPU 4 not free ($(gpu_used) MiB)"; exit 2; }; done
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  ( unset PYTHONPATH LD_LIBRARY_PATH; export PATH=$(dirname $PY):$PATH
    exec setsid $PY -m vllm.entrypoints.openai.api_server --host 127.0.0.1 --port $PORT --dtype bfloat16 \
      --max-model-len 131072 --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' "$@" ) > $X/logs/vllm_$nm.log 2>&1 &
  SP=$!; t0=$(date +%s)
  until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "\"$chk\""; do
    kill -0 $SP 2>/dev/null || { log "ABORT: vLLM $nm exited ($(grep -i error $X/logs/vllm_$nm.log | tail -2 | cut -c1-300))"; exit 25; }
    [ $(( $(date +%s) - t0 )) -lt 1800 ] || { log "ABORT: vLLM $nm not ready in 30 min"; exit 25; }
    sleep 10
  done
  log "$nm vLLM ready ($(( $(date +%s) - t0 )) s) on 127.0.0.1:$PORT; $(grep -h 'GPU KV cache size' $X/logs/vllm_$nm.log | tail -1 | sed 's/.*GPU KV/GPU KV/' | cut -c1-80)"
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
  local M=$X/meas_$nm EP=$X/meas_$nm/runs/episodes_T4/$meth try
  [ -f $X/$nm.DONE ] && { log "$nm already done"; return 0; }
  for try in 1 2 3; do
    [ -f $M/state/T4.done ] && mv $M/state/T4.done $M/state/T4.done.$(date +%s)
    start_srv $nm $served "$@"
    local t1=$(date +%s); log "$nm generating (try $try)"
    M=$M URLS=http://127.0.0.1:$PORT/v1 TOKENIZER=$tok ARM_METHOD=$meth ARM_ACTOR="$actor" ARM_CKPT="$ckpt" SERVED=$served \
      FAMS=T4 CONC=30 NS=3 PF_T4=$PF bash $C/measure_seeds.sh >> $X/logs/measure_$nm.log 2>&1
    local rc=$?; stop_srv
    local nf=$(failed_aside $EP); local ne=$(ls $EP/*__s[012].jsonl 2>/dev/null | wc -l)
    log "$nm: client+verify rc=$rc after $(( $(date +%s) - t1 )) s; episodes $ne; failed footers moved aside: $nf"
    if [ "$nf" = 0 ] && [ $rc -eq 0 ] && [ "$ne" = $NE ]; then touch $X/$nm.DONE; return 0; fi
  done
  log "ABORT: $nm not clean after 3 tries"; exit 8
}
log "start"
line base27b base_qwen38 rl9b $B27 "Qwen/Qwen3.8-27B@1d4bf0f2" "base model, no adapter ($B27)" -- \
  --model $B27 --served-model-name rl9b --gpu-memory-utilization 0.90 --max-num-seqs 64
touch $X/GEN_DONE
log "END (GPU 4 released)"
