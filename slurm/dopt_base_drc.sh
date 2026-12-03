#!/bin/bash
# Base Qwen3.8-27B arm of pilot1 on drc (coordinator 12-02): vLLM on GPU 4 (RTX PRO 6000), harness client on
# drc's CPUs against 127.0.0.1. Same 40 pilot problems, B = 40, thinking force-closed at 8,000 (the shared
# render; template default effort xhigh: enable_thinking / reasoning_effort unset), 3 seeds.
# Resumable: finished episodes are skipped. Waits for GPU 4 under the shared lock /storage/wxu/con1/arm/gpu4.lock
# and for its memory to be below 5 GB (legal_helper holds ~1 GB there and is left alone).
#
#   bash slurm/dopt_base_drc.sh            # serve + run + replay + score
# Inputs expected under R=/storage/wxu/dopt:
#   repo/harness/dopt          this harness checkout
#   runs/pilot1_base/problems.jsonl   the pilot problem file (copied from trace pilot1/problems.jsonl)
#   solvers/env.sh             the families' solver bundle (sets DOPT_NGSPICE, DOPT_XFOIL, DOPT_PDK, PATH)
set -uo pipefail
R=/storage/wxu/dopt
H=$R/repo/harness
OUT=$R/runs/pilot1_base
VPY=${VPY:-/storage/wenwenw/envs/vllm_drc/bin/python}       # vLLM 0.29.0 (~/.conda/envs/vllm fails: ncclCommResume)
HENV=${HENV:-$R/envs/harness}
HPY=$HENV/bin/python
MODEL=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
GPU=${GPU:-4}
UTIL=${UTIL:-0.85}                                           # <= 0.88 (legal_helper shares the GPU)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1
export HF_HOME=/storage/wxu/huggingface HF_HUB_CACHE=/storage/wxu/huggingface/hub
export XDG_CACHE_HOME=$R/cache/xdg PIP_CACHE_DIR=$R/cache/pip CONDA_PKGS_DIRS=$R/cache/conda_pkgs
export VLLM_CACHE_ROOT=$R/cache/vllm CUDA_CACHE_PATH=$R/cache/nv VLLM_NO_USAGE_STATS=1 TMPDIR=$R/tmp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
mkdir -p $OUT/logs $R/tmp $R/cache
[ -s $OUT/problems.jsonl ] || { echo "ABORT: $OUT/problems.jsonl missing"; exit 2; }
[ -f $R/solvers/env.sh ] || { echo "ABORT: solver bundle $R/solvers/env.sh missing"; exit 2; }
source $R/solvers/env.sh
if ! $HPY -c 'import numpy, scipy, skfem, transformers, jinja2' 2>/dev/null; then
  [ -x $HPY ] || python3 -m venv $HENV
  $HENV/bin/pip install -q --upgrade pip
  $HENV/bin/pip install -q numpy scipy scikit-fem==12.0.2 transformers jinja2
fi
cd $H
echo "=== $(date '+%F %T') base arm: $(wc -l < $OUT/problems.jsonl) problems, GPU $GPU"
exec 9>/storage/wxu/con1/arm/gpu4.lock
flock 9; echo "=== $(date '+%F %T') holding gpu4.lock"
USED=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
while [ "${USED:-99999}" -ge 5000 ]; do sleep 120; USED=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); done
PORT=$($HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
setsid $VPY -m vllm.entrypoints.openai.api_server --model $MODEL --served-model-name base --host 127.0.0.1 --port $PORT \
  --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization $UTIL --max-num-seqs ${MAX_SEQS:-48} \
  --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' > $OUT/logs/vllm.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { echo "ABORT: vLLM exited"; tail -30 $OUT/logs/vllm.log; exit 7; }
  [ $(( $(date +%s) - T0 )) -lt 3600 ] || { echo "ABORT: vLLM not ready in 1 h"; exit 7; }
  sleep 10
done
echo "=== $(date '+%F %T') server ready on 127.0.0.1:$PORT"
$HPY -m dopt.cli llm --problems $OUT/problems.jsonl --base-url http://127.0.0.1:$PORT/v1 --model base \
  --tokenizer $MODEL --method base_qwen38 --actor-id Qwen/Qwen3.8-27B@1d4bf0f2 --seeds 3 \
  --concurrency ${CONC:-40} --think-budget 8000 --answer-cap 1024 --max-model-len 65536 \
  --temperature 0.6 --top-p 0.95 --top-k 20 --no-token-ids --out $OUT/episodes > $OUT/logs/client.log 2>&1
echo "=== $(date '+%F %T') client exit $?"
kill -TERM -- -$SP 2>/dev/null; sleep 15
$HPY -m dopt.cli verify --episodes $OUT/episodes --problems $OUT/problems.jsonl --workers 16 --out $OUT/verify.json
$HPY -m dopt.cli score --episodes $OUT/episodes --out $OUT/summary.json
~/bin/gbk.sh $OUT drc/storage/dopt/runs/pilot1_base keep
echo "=== $(date '+%F %T') done"
