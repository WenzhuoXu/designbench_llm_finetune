#!/bin/bash
# Base Qwen3.8-27B on v4 TRAIN problems, drc GPU 4 (coordinator 12-03): prefix-pool input for B1
# (design_v2 §10 gap; spec §7: prefixes from teacher AND base-model episodes, replay-verified).
# Not a measurement; it never mixes with the heldout runs. Same client and settings as the heldout base
# arm: template-default effort (render kwargs {preserve_thinking: False}), B 40, thinking force-closed at
# 8,000, T 0.6 / top-p 0.95 / top-k 20, max-model-len 131072; seed 0 only. vLLM --max-num-seqs 12 (the KV
# cap of one RTX PRO 6000 at 20-50k-token prompts + 8k thinking) and 12 client episodes at a time, in the
# family order T2, T4, T3, T1 (one problems file, submitted in that order). Per-decision checkpoints:
# restarting this script resumes every unfinished episode. Replay verify per family, Drive backup (keep).
#   bash slurm/dopt_v4_train_base_drc.sh
set -uo pipefail
R=/storage/wxu/dopt
H=$R/repo/harness
OUT=$R/runs/v4_train_base
IN=$R/data/families/v4
VPY=${VPY:-/storage/wenwenw/envs/vllm_drc/bin/python}       # vLLM 0.29.0
MODEL=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
GPU=4
UTIL=${UTIL:-0.85}
FAMS=${FAMS:-"T2"}                              # 12-03 09:50: drc claims T2; Orchard stage 15 runs T4 T3 T1
SEQS=${SEQS:-12}
DREL=trace/scratch/dopt/data/families/v4
RC=${RCLONE:-rclone}
[ -f $R/solvers/env.sh ] || { echo "ABORT: solver bundle $R/solvers missing"; exit 2; }
[ -f $H/dopt/FORMAT_V2 ] || { echo "ABORT: $H lacks dopt/FORMAT_V2"; exit 3; }
source $R/solvers/env.sh
export DOPT_CODE=$H PYTHONPATH=$H
HPY=$DOPT_PY
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1
export HF_HOME=/storage/wxu/huggingface HF_HUB_CACHE=/storage/wxu/huggingface/hub
export XDG_CACHE_HOME=$R/cache/xdg PIP_CACHE_DIR=$R/cache/pip CONDA_PKGS_DIRS=$R/cache/conda_pkgs
export VLLM_CACHE_ROOT=$R/cache/vllm CUDA_CACHE_PATH=$R/cache/nv VLLM_NO_USAGE_STATS=1 TMPDIR=$R/tmp
mkdir -p $OUT/logs $IN $R/tmp
cd $H
log() { echo "=== $(date '+%F %T') $*"; }

# inputs: the train files of every family (copied from the trace relay on Drive when missing)
: > $OUT/problems_train.jsonl
for F in $FAMS; do
  if [ ! -s $IN/$F/train.jsonl ]; then
    $RC copy gdrive:dopt_backup/$DREL/$F $IN/$F -l >> $OUT/logs/relay.log 2>&1 || { log "ABORT: copy of $F failed"; exit 4; }
  fi
  if ! $HPY -m dopt.solver_check $IN/$F/train.jsonl --per source --n 1 --out $OUT/logs/$F.check.json > $OUT/logs/$F.check.log 2>&1; then
    log "$F: SOLVER MISMATCH on drc (logs/$F.check.log); family left out"; continue
  fi
  cat $IN/$F/train.jsonl >> $OUT/problems_train.jsonl
  log "$F: $(wc -l < $IN/$F/train.jsonl) train problems, solver check exact"
done
log "train base arm: $(wc -l < $OUT/problems_train.jsonl) problems ($FAMS), seed 0, GPU $GPU, $SEQS sequences"
# claims (12-03 09:50: Orchard stage 15 runs the other train problems): drc's problem ids, on Drive for the
# Orchard login helper; Orchard leaves these to drc
mkdir -p $OUT/state
$HPY -c "import json,sys; [print(json.loads(l)['problem_id']) for l in open(sys.argv[1]) if l.strip()]" \
  $OUT/problems_train.jsonl > $OUT/state/drc_claims.txt
$RC copyto $OUT/state/drc_claims.txt gdrive:dopt_backup/drc/storage/dopt/runs/v4_train_base/state/drc_claims.txt \
  && log "claims: $(wc -l < $OUT/state/drc_claims.txt) problems on Drive" || log "claims: Drive copy FAILED"

exec 9>/storage/wxu/con1/arm/gpu4.lock
flock 9; log "holding gpu4.lock"
USED=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
while [ "${USED:-99999}" -ge 5000 ]; do sleep 120; USED=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); done
PORT=$($HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $VPY -m vllm.entrypoints.openai.api_server --model $MODEL --served-model-name base \
  --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len ${MAXLEN:-131072} --gpu-memory-utilization $UTIL \
  --max-num-seqs $SEQS --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' ) > $OUT/logs/vllm.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited"; tail -30 $OUT/logs/vllm.log; exit 7; }
  [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT: vLLM not ready in 1 h"; exit 7; }
  sleep 10
done
log "server ready on 127.0.0.1:$PORT"
$HPY -m dopt.cli llm --problems $OUT/problems_train.jsonl --base-url http://127.0.0.1:$PORT/v1 --model base \
  --tokenizer $MODEL --method base_qwen38 --actor-id Qwen/Qwen3.8-27B@1d4bf0f2 --seeds 1 \
  --concurrency $SEQS --think-budget 8000 --answer-cap 1024 --max-model-len ${MAXLEN:-131072} \
  --temperature 0.6 --top-p 0.95 --top-k 20 --no-token-ids --out $OUT/episodes > $OUT/logs/client.log 2>&1
log "client exit $? ($(tail -1 $OUT/logs/client.log | cut -c1-200))"
kill -TERM -- -$SP 2>/dev/null; sleep 15
$HPY -m dopt.cli verify --episodes $OUT/episodes --problems $OUT/problems_train.jsonl --workers 16 \
  --out $OUT/verify.json > $OUT/logs/verify.log 2>&1
$HPY - $OUT/verify.json $OUT/episodes/base_qwen38 "$FAMS" > $OUT/verify_per_family.json <<'EOF'
import json, glob, os, sys
v, d, fams = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3].split()
bad = {f.get("episode_id") for f in v.get("failures", [])}
out = {}
for F in fams:
    eps = [os.path.basename(p)[:-6] for p in glob.glob(os.path.join(d, F + "_*__s0.jsonl"))]
    out[F] = {"episodes": len(eps), "replay_ok": sum(1 for e in eps if e.replace("__s0", "__base_qwen38__s0") not in bad)}
print(json.dumps(out))
EOF
log "verify per family: $(cat $OUT/verify_per_family.json)"
~/bin/gbk.sh $OUT drc/storage/dopt/runs/v4_train_base keep
log "done"
