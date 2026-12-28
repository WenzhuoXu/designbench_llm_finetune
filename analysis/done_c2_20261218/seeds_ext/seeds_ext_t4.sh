#!/bin/bash
# Held-out seed expansion, T4 (coordinator 12-28 06:3x, owner 12-27): cs3 and fcr1g17 on T4 seeds 3.., in blocks of 3 seeds,
# on drc GPU 4, each line served as its stored seeds 0-2 reading; after each block the seed-count rule is recomputed on
# all finished seeds (k_rule.py: paired fcr1g17 - cs3 S_40 on the record file, one-way over problems; k = smallest
# integer with s_w^2 / k <= s_b^2); the expansion stops when k <= seeds done, or at seeds 0-20 (the T1pub ruler).
#
# cs3: one vLLM, base Qwen3.5-9B @ c2022362 + run3/final (sha1 072eadbc1d5d) as LoRA "sft9b_r3", gpu-mem .75,
#   max-num-seqs 48 (= t4r2/code/eval_cs3_t4r2.sh, 12-13); client t4r2/code/measure_t4r2.sh unchanged (harness
#   t4r2/repo, CONC 30 as stored); problem file = the stored run's file per problem: t4r2/data/heldout_prelim.jsonl for
#   the nine problems run there, record data/T4.jsonl for T4_board_0108 (stored episodes from Orchard, same adapter).
# fcr1g17: one vLLM on the bf16 merged copy (served rl9b, gpu-mem .90, max-num-seqs 64), client measure_seeds.sh
#   (harness pkb1/harness_rs1 = 55159df) on data/T4.jsonl, CONC 30 (stored: 4 Orchard servers).
# Stored seeds 0-2 are copied in; dopt.cli llm --seeds K skips finished episodes. A failed footer is moved to
# <line>/failed_rerun/ and that block is run again (same problem, same seed).
# Usage: nohup bash seeds_ext_t4.sh > /storage/wxu/done_c2/seeds_ext/logs/driver_T4.out 2>&1 &
set -uo pipefail
W=/home/wxu/dopt_9b; T=$W/t4r2; D=/storage/wxu/done_c2; C=$D/code; X=$D/seeds_ext
F=T4; KMAX=21
PY=/storage/wenwenw/envs/vllm_drc/bin/python
MODEL=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
ADAPTER=$W/run3/final; MERGED=$D/models/merged_fcr1g17
MC=$X/meas_cs3_T4; MF=$X/meas_fcr1g17_T4
EC=$MC/runs/sft/episodes_T4/cs3_qwen35_9b; EF=$MF/runs/episodes_T4/fcr1_qwen35_9b_g17
PF_REC=$D/data/T4.jsonl; PF_CS3=$X/data/T4_cs3_stored.jsonl
LOG=$X/RUN_LOG_T4.txt
mkdir -p $X/logs $X/data $X/krule $X/tmp $EC $EF $D/cache
log() { echo "$(date '+%F %T') [ext T4] $*" | tee -a $LOG; }
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8
export TMPDIR=$X/tmp VLLM_CACHE_ROOT=$D/cache/vllm CUDA_CACHE_PATH=$D/cache/nv VLLM_NO_USAGE_STATS=1
export VLLM_USE_FLASHINFER_SAMPLER=0 TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
export XDG_CACHE_HOME=$D/cache/xdg FLASHINFER_WORKSPACE_BASE=$D/cache/flashinfer
case "$(nvidia-smi -i 4 --query-gpu=name --format=csv,noheader)" in *"RTX PRO 6000"*) ;; *) log "ABORT: GPU 4 name"; exit 2 ;; esac
[ "$(sha1sum < $ADAPTER/adapter_model.safetensors | cut -c1-12)" = 072eadbc1d5d ] || { log "ABORT: run3/final sha1"; exit 4; }
(cd $T && md5sum -c --quiet <(grep -E 'measure_t4r2.sh|families_init.py' code/MD5SUMS)) || { log "ABORT: t4r2 client md5"; exit 4; }
[ -f $MERGED/.md5ok ] && [ -s $MERGED/MERGE.json ] || { log "ABORT: $MERGED incomplete"; exit 4; }
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1; HPY=$DOPT_PY; HARN=/storage/wxu/dopt/repo/harness

# problem file for cs3: each problem from the file its stored episodes ran under (problem_sha checked against the headers)
$HPY - "$T/data/heldout_prelim.jsonl" "$PF_REC" "$PF_CS3" "$D/meas_cs3/episodes_T4" <<'EOF' || { log "ABORT: cs3 problem file"; exit 4; }
import json, sys, glob, os
pre = {json.loads(l)["problem_id"]: l for l in open(sys.argv[1]) if l.strip()}
rec = [json.loads(l)["problem_id"] for l in open(sys.argv[2]) if l.strip()]
recl = {json.loads(l)["problem_id"]: l for l in open(sys.argv[2]) if l.strip()}
with open(sys.argv[3], "w") as o:
    for p in rec:
        o.write(pre[p] if p in pre else recl[p])
print("cs3 problem file:", {p: ("prelim" if p in pre else "record") for p in rec})
EOF
for f in $D/meas_cs3/episodes_T4/*__s[012].jsonl; do [ -s $EC/$(basename $f) ] || cp -p $f $EC/; done
for f in $D/meas_fcr1g17/episodes_T4/*__s[012].jsonl; do [ -s $EF/$(basename $f) ] || cp -p $f $EF/; done
log "stored seeds 0-2 copied: cs3 $(ls $EC/*__s[012].jsonl | wc -l), fcr1g17 $(ls $EF/*__s[012].jsonl | wc -l)"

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
      --max-model-len 131072 --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' "$@" ) > $X/logs/vllm_$nm.log 2>&1 &
  SP=$!; t0=$(date +%s)
  until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "\"$chk\""; do
    kill -0 $SP 2>/dev/null || { log "ABORT: vLLM $nm exited ($(grep -i error $X/logs/vllm_$nm.log | tail -2 | cut -c1-300))"; exit 25; }
    [ $(( $(date +%s) - t0 )) -lt 1800 ] || { log "ABORT: vLLM $nm not ready in 30 min"; exit 25; }
    sleep 10
  done
  log "$nm vLLM ready ($(( $(date +%s) - t0 )) s) on 127.0.0.1:$PORT"
}
failed_aside() {  # dir: move episodes whose footer has failed set; prints the count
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
run_cs3() {  # K
  local K=$1 try
  for try in 1 2 3; do
    start_srv cs3 sft9b_r3 --model $MODEL --served-model-name base --gpu-memory-utilization 0.75 --max-num-seqs 48 \
      --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b_r3=$ADAPTER"
    local t1=$(date +%s)
    URLS=http://127.0.0.1:$PORT/v1 ADAPTER=$ADAPTER CONC=30 SEED_PHASES=$K ARMS=sft NO_BACKUP=1 M=$MC FAMS=T4 \
      PF_T4=$PF_CS3 bash $T/code/measure_t4r2.sh >> $X/logs/measure_cs3_T4.log 2>&1
    local rc=$?; stop_srv
    local nf=$(failed_aside $EC)
    log "cs3 seeds 0-$((K-1)): client+verify rc=$rc after $(( $(date +%s) - t1 )) s; failed footers moved aside: $nf"
    if [ "$nf" = 0 ] && [ $rc -eq 0 ]; then return 0; fi
    [ -f $MC/state/sft_T4.n$K.done ] && mv $MC/state/sft_T4.n$K.done $MC/state/sft_T4.n$K.done.$(date +%s)
  done
  log "ABORT: cs3 block K=$K not clean after 3 tries"; exit 8
}
run_fcr1() {  # K
  local K=$1 try
  for try in 1 2 3; do
    [ -f $MF/state/T4.done ] && mv $MF/state/T4.done $MF/state/T4.done.$(date +%s)
    start_srv fcr1g17 rl9b --model $MERGED --served-model-name rl9b --gpu-memory-utilization 0.90 --max-num-seqs 64
    local t1=$(date +%s)
    M=$MF URLS=http://127.0.0.1:$PORT/v1 TOKENIZER=$MERGED ARM_METHOD=fcr1_qwen35_9b_g17 \
      ARM_ACTOR="Qwen/Qwen3.5-9B@c2022362+fcr1-step17-adapter@67fe0ef47b02(merged on the fcr1 start 'pkb1g18', /project/community/wxu2/dopt_b1_9b/merged_pkb1g18)" \
      ARM_CKPT="fcr1 step 17 (fcr1/ckpt_gpg/global_step_17/actor) (LoRA r/alpha 64 128.0, merged bf16; drc copy of Orchard dopt_b1_9b/merged_fcr1g17)" \
      FAMS=T4 CONC=30 NS=$K PF_T4=$PF_REC bash $C/measure_seeds.sh >> $X/logs/measure_fcr1g17_T4.log 2>&1
    local rc=$?; stop_srv
    local nf=$(failed_aside $EF)
    log "fcr1g17 seeds 0-$((K-1)): client+verify rc=$rc after $(( $(date +%s) - t1 )) s; failed footers moved aside: $nf"
    if [ "$nf" = 0 ] && [ $rc -eq 0 ]; then return 0; fi
  done
  log "ABORT: fcr1g17 block K=$K not clean after 3 tries"; exit 8
}

for K in $(seq 6 3 $KMAX); do
  log "block seeds $((K-3))-$((K-1)) start"
  run_cs3 $K
  run_fcr1 $K
  OUT=$X/krule/k_rule_T4_s0-$((K-1)).json
  PYTHONPATH=$C:$HARN $HPY $C/k_rule.py $PF_REC $EF $EC 999 0-$((K-1)) > $OUT 2> $X/logs/k_rule_T4_$K.err \
    || { log "ABORT: k_rule on seeds 0-$((K-1)) ($(tail -1 $X/logs/k_rule_T4_$K.err))"; exit 9; }
  KR=$($HPY -c "import json,math; j=json.load(open('$OUT')); print(math.ceil(j['s_w2']/j['s_b2']) if j['s_b2']>0 else 'none')")
  log "seeds 0-$((K-1)) done: $($HPY -c "import json; j=json.load(open('$OUT')); print('pairs', j['pairs_used'], 'mean d %.4f s_b2 %.5f s_w2 %.5f' % (j['mean_diff'], j['s_b2'], j['s_w2']))"); k = $KR"
  if [ "$KR" != none ] && [ "$KR" -le "$K" ]; then log "rule met at seeds 0-$((K-1)) (k = $KR); expansion ends"; break; fi
done
touch $X/T4_DONE
log "END"
