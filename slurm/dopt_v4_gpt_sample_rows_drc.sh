#!/bin/bash
# A3 addendum (coordinator 12-03): GPT format v1 (R) sample rows from the 12 A2 T2 gpt-6.2-sol episodes,
# 5 decisions each (repair first, spread over j). The thinking comes from the base vLLM server j2881 already
# runs on drc (127.0.0.1:$PORT, served name 'base'), concurrency 4 so its T2 train-base run keeps going; no
# new GPU job (this job uses CPU only). Episodes come from Drive (the A2 originals; the teacher copies under
# teacher_gpt/T2 differ only in actor kind). Outputs go to Drive for trace (runs/harness/v4/teacher_gpt/).
#   PORT=58407 bash slurm/dopt_v4_gpt_sample_rows_drc.sh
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
mkdir -p $W/episodes
curl -sf "http://127.0.0.1:${PORT:?PORT}/v1/models" > /dev/null || { log "ABORT: no server on 127.0.0.1:$PORT"; exit 2; }
$RC copy gdrive:dopt_backup/trace/scratch/dopt/runs/harness/v4/teacher_select/gpt62sol/teacher_gpt62sol $W/episodes \
    --include '*.jsonl' --contimeout 20s --timeout 300s
log "episodes: $(ls $W/episodes/*.jsonl | wc -l)"
$DOPT_PY -m dopt.sample_rows_v1 --episodes $W/episodes --tokenizer $MODEL --base-url http://127.0.0.1:$PORT/v1 \
    --model base --out $W/sample_rows_v1 --per-episode 5 --concurrency 4 --think-budget 8000
log "sample rows exit $?"
$RC copy $W gdrive:dopt_backup/drc/storage/dopt/runs/teacher_gpt_sample --exclude 'episodes/**' \
    --contimeout 20s --timeout 300s && log "pushed to gdrive:dopt_backup/drc/storage/dopt/runs/teacher_gpt_sample"
log "done"
