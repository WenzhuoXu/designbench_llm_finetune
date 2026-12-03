#!/bin/bash
# GPT rows format v2 sample (coordinator 12-03 ~14:00): plan-first continuation on the same 60 decisions of the
# 12 A2 T2 gpt-6.2-sol episodes as v1. The base vLLM server j2881 runs on drc (127.0.0.1:$PORT, served name
# 'base') continues GPT's rationale prefilled as its own plan, then writes its own answer; concurrency 4 so the
# T2 train-base run keeps going; no new GPU job (this job uses CPU only). Outputs go to Drive for trace.
#   PORT=58407 bash slurm/dopt_v4_gpt_sample_rows_v2_drc.sh
set -uo pipefail
R=/storage/wxu/dopt
H=$R/repo/harness
W=$R/runs/teacher_gpt_sample
MODEL=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
RC=${RCLONE:-rclone}
source $R/solvers/env.sh
export DOPT_CODE=$H PYTHONPATH=$H CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HOME=/storage/wxu/huggingface HF_HUB_CACHE=/storage/wxu/huggingface/hub
export XDG_CACHE_HOME=$R/cache/xdg PIP_CACHE_DIR=$R/cache/pip CONDA_PKGS_DIRS=$R/cache/conda_pkgs
log() { echo "=== $(date '+%F %T') $*"; }
cd $H
curl -sf "http://127.0.0.1:${PORT:?PORT}/v1/models" > /dev/null || { log "ABORT: no server on 127.0.0.1:$PORT"; exit 2; }
log "episodes: $(ls $W/episodes/*.jsonl | wc -l) (the v1 inputs)"
$DOPT_PY -m dopt.sample_rows_v2 --episodes $W/episodes --tokenizer $MODEL --base-url http://127.0.0.1:$PORT/v1 \
    --model base --out $W/sample_rows_v2 --per-episode 5 --concurrency 4 --think-budget 8000 \
    --same-as $W/sample_rows_v1_all.jsonl
log "sample rows v2 exit $?"
$RC copy $W gdrive:dopt_backup/drc/storage/dopt/runs/teacher_gpt_sample --include 'sample_rows_v2*' \
    --contimeout 20s --timeout 300s && log "pushed to gdrive:dopt_backup/drc/storage/dopt/runs/teacher_gpt_sample"
log "done"
