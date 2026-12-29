#!/bin/bash
# Review 12-29 round 8, Task 8.11: base 27B on held-out T4 seeds 3-8, prepared on drc; LAUNCH ONLY on Gemini's
# confirmation (Trigger 1), after Job 4 (rev1229/job4/ALL_DONE).
# Contract = the stored base 27B seeds 0-2 reading (run_base_drc.sh 27b; episode headers of done_c2/meas_27b): Qwen3.8-27B
#   snapshot 1d4bf0f2, vLLM bf16 on 127.0.0.1, served rl9b, gpu-mem .90, max-num-seqs 64, max-model-len 131072, prefix
#   caching, no enforce_eager; client measure_seeds.sh (harness pkb1/harness_rs1 = 55159df, think budget 8000, answer cap
#   1024, T 1.0 / top-p .95 / top-k 20 / presence 1.5), CONC 16 as stored; record file data/T4.jsonl (md5 6b967bd3).
# Stored seeds 0-2 are copied in; dopt.cli llm --seeds 9 skips finished episodes, so only seeds 3-8 (60 episodes) run.
# A failed footer is moved to failed_rerun/ and the block is run again (at most 3 tries).
# Then the stored T4 finisher (fin_drc_ext.sh, unchanged) at nice 19 on seeds 3-5 and 6-8, the join with the stored
# seeds 0-2 table tables/T4_27b.json, and paired_c2.py fcr1g17 - 27b and cs3 - 27b on seeds 0-8 and 3-8 (the fcr1g17 /
# cs3 seeds 0-8 tables are r8_cpu.sh's).
# Usage (detached, GPU 4): bash seeds_ext_t4_27b.sh
set -uo pipefail
W=/home/wxu/dopt_9b; D=/storage/wxu/done_c2; C=$D/code; X=$D/seeds_ext
PY=/storage/wenwenw/envs/vllm_drc/bin/python
B27=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
M=$X/meas_27b_T4; E=$M/runs/episodes_T4/base_qwen38; PF=$D/data/T4.jsonl; LOG=$X/RUN_LOG_T4_27b.txt
mkdir -p $X/logs $X/tmp $X/tables $E $D/cache
log() { echo "$(date '+%F %T') [ext T4 27b] $*" | tee -a $LOG; }
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8
export TMPDIR=$X/tmp VLLM_CACHE_ROOT=$D/cache/vllm CUDA_CACHE_PATH=$D/cache/nv VLLM_NO_USAGE_STATS=1
export VLLM_USE_FLASHINFER_SAMPLER=0 TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
export XDG_CACHE_HOME=$D/cache/xdg FLASHINFER_WORKSPACE_BASE=$D/cache/flashinfer
case "$(nvidia-smi -i 4 --query-gpu=name --format=csv,noheader)" in *"RTX PRO 6000"*) ;; *) log "ABORT: GPU 4 name"; exit 2 ;; esac
[ -f $D/rev1229/job4/ALL_DONE ] || { log "ABORT: Job 4 not finished (rev1229/job4/ALL_DONE missing)"; exit 2; }
[ -s $B27/config.json ] || { log "ABORT: 27B snapshot missing"; exit 4; }
[ "$(md5sum < $PF | cut -c1-8)" = 6b967bd3 ] || { log "ABORT: record file md5"; exit 4; }
for f in seeds_ext/tables/T4_fcr1g17_s0to8.json seeds_ext/tables/T4_cs3_s0to8.json tables/T4_27b.json; do
  [ -s $D/$f ] || { log "ABORT: $f missing (r8_cpu.sh)"; exit 4; }
done
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1; HPY=$DOPT_PY
for f in $D/meas_27b/runs/episodes_T4/base_qwen38/*__s[012].jsonl; do [ -s $E/$(basename $f) ] || cp -p $f $E/; done
[ $(ls $E/*__s[012].jsonl | wc -l) -eq 30 ] || { log "ABORT: stored seeds 0-2 count"; exit 4; }
log "stored seeds 0-2 copied: $(ls $E/*__s[012].jsonl | wc -l)"

exec 9>$W/gpu4.lock; flock -n 9 || { log "ABORT: gpu4.lock held"; exit 2; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
SP=""
stop_srv() { [ -n "$SP" ] && { kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null; }; SP=""; }
trap 'stop_srv' EXIT
trap 'log "TERM: stopped (a rerun resumes: finished episodes are skipped)"; exit 75' TERM INT
start_srv() {
  local t0=$(date +%s); until [ "$(gpu_used)" -lt 3000 ]; do sleep 20; [ $(( $(date +%s) - t0 )) -lt 900 ] || { log "ABORT: GPU 4 not free ($(gpu_used) MiB)"; exit 2; }; done
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  ( unset PYTHONPATH LD_LIBRARY_PATH; export PATH=$(dirname $PY):$PATH
    exec setsid $PY -m vllm.entrypoints.openai.api_server --model $B27 --served-model-name rl9b --host 127.0.0.1 --port $PORT \
      --dtype bfloat16 --max-model-len 131072 --gpu-memory-utilization 0.90 --max-num-seqs 64 --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"video":0}' ) > $X/logs/vllm_27b_T4.log 2>&1 &
  SP=$!; t0=$(date +%s)
  until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"rl9b"'; do
    kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -i error $X/logs/vllm_27b_T4.log | tail -2 | cut -c1-300))"; exit 25; }
    [ $(( $(date +%s) - t0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
    sleep 10
  done
  log "vLLM ready ($(( $(date +%s) - t0 )) s) on 127.0.0.1:$PORT; $(grep -hE 'GPU KV cache size' $X/logs/vllm_27b_T4.log | tail -1 | cut -c1-120)"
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
ok=0
for try in 1 2 3; do
  [ -f $M/state/T4.done ] && mv $M/state/T4.done $M/state/T4.done.$(date +%s)
  start_srv
  t1=$(date +%s)
  M=$M URLS=http://127.0.0.1:$PORT/v1 TOKENIZER=$B27 ARM_METHOD=base_qwen38 ARM_ACTOR="Qwen/Qwen3.8-27B@1d4bf0f2" \
    ARM_CKPT="base model, no adapter ($B27)" FAMS=T4 CONC=16 NS=9 PF_T4=$PF bash $C/measure_seeds.sh >> $X/logs/measure_27b_T4.log 2>&1
  rc=$?; stop_srv
  nf=$(failed_aside $E)
  log "27b seeds 0-8: client+verify rc=$rc after $(( $(date +%s) - t1 )) s; failed footers moved aside: $nf; episodes $(ls $E/*.jsonl | wc -l)"
  if [ "$nf" = 0 ] && [ $rc -eq 0 ] && [ $(ls $E/*.jsonl | wc -l) -eq 90 ]; then ok=1; break; fi
done
[ $ok = 1 ] || { log "ABORT: not clean after 3 tries"; exit 8; }
flock -u 9; exec 9>&-
log "GPU 4 released"

cd $D
for S in 35 68; do
  EE=$D/meas_27b_s$S/episodes_T4; mkdir -p $EE
  for k in $(seq ${S:0:1} ${S:1:1}); do cp -p $E/*__s$k.jsonl $EE/; done
  [ $(ls $EE/*.jsonl | wc -l) -eq 30 ] || { log "ABORT: $EE count"; exit 3; }
  WORKERS=4 nice -n 19 bash $C/fin_drc_ext.sh 27b_s$S T4 >> $X/logs/fin_27b_T4.out 2>&1
  log "T4 finish 27b_s$S: $(tail -1 $X/logs/fin_27b_T4.out)"
done
$HPY - <<'PY' >> $X/logs/join_27b_T4.out 2>&1 || { log "ABORT: join"; exit 9; }
import json
for lo, files in ((0, ["tables/T4_27b.json"]), (3, [])):
    files = files + ["tables/T4_27b_s35.json", "tables/T4_27b_s68.json"]
    eps, seen = [], set()
    for f in files:
        for e in json.load(open(f))["episodes"]:
            k = (e["problem_id"], e["seed"]); assert k not in seen, (f, k); seen.add(k); eps.append(e)
    assert len(eps) == 10 * (9 - lo), (lo, len(eps))
    json.dump({"summary": {"joined": files}, "episodes": eps}, open("seeds_ext/tables/T4_27b_s%dto8.json" % lo, "w"), indent=1)
    print(lo, len(eps))
PY
for R in 0 3; do
  python3 $C/paired_c2.py data/T4.jsonl $X/tables/paired_T4_fin_27b_s$R-8.json \
    "fcr1g17-27b=seeds_ext/tables/T4_fcr1g17_s${R}to8.json-seeds_ext/tables/T4_27b_s${R}to8.json" \
    "cs3-27b=seeds_ext/tables/T4_cs3_s${R}to8.json-seeds_ext/tables/T4_27b_s${R}to8.json" \
    > $X/tables/paired_T4_fin_27b_s$R-8.out 2>&1
  log "pairs seeds $R-8 rc $?"
done
touch $X/T4_27b_DONE
log "END"
