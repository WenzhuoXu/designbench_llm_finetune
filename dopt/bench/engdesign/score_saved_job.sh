#!/bin/bash
# Scoring-only pass over the repo's own saved model outputs (EngDesign-Open/<task>/logs),
# all 67 tasks, inside the EngDesign image. No model is queried.
#   sbatch -p cpuonly-debug -c 8 --mem=32G -t 03:00:00 score_saved_job.sh
set -euo pipefail
# Caches off /trace/home (coordinator storage rule 12-02); set after any `module load`.
DOPT_CACHE=${DOPT_BENCH_CACHE:-/trace/scratch/biosimmlab/wxu2/dopt_bench/cache}
export CONDA_PKGS_DIRS=$DOPT_CACHE/conda_pkgs PIP_CACHE_DIR=$DOPT_CACHE/pip XDG_CACHE_HOME=$DOPT_CACHE/xdg APPTAINER_CACHEDIR=$DOPT_CACHE/apptainer UV_CACHE_DIR=$DOPT_CACHE/uv
SCR=${SCR:-/trace/scratch/biosimmlab/wxu2/dopt_bench}
ENV=${ENV:-$SCR/envs/engdesign}
SIF=$ENV/engdesign.sif
REPO=${REPO:-/trace/home/wxu2/dopt/bench/repo/EngDesign}
RUN=${RUN:-$SCR/runs/engdesign/scoring_saved}
WORKERS=${WORKERS:-8}
unset PYTHONPATH PYTHONHOME

mkdir -p "$RUN/home"
# Xvfb (non-root) will not create its socket dir itself; the container shares the host /tmp.
mkdir -p /tmp/.X11-unix 2>/dev/null && chmod 1777 /tmp/.X11-unix 2>/dev/null || true
# Evaluators write into their task folders (code.sv, controllers, ...): score a copy.
rsync -a --delete --exclude .git "$REPO/" "$RUN/EngDesign/"
rm -rf "$RUN/out"

apptainer exec --cleanenv --home "$RUN/home:/home/engdesign" \
  --bind "$RUN:/runs" --bind "$RUN/EngDesign:/app" --bind "$ENV:/env" --bind "$REPO:/pristine:ro" \
  --pwd /app "$SIF" \
  xvfb-run -a -e /dev/stdout --server-args="-screen 0 1024x768x24" \
  python3 /env/scripts/score_saved.py --repo /app --task_dir /app/EngDesign-Open \
    --pristine_task_dir /pristine/EngDesign-Open \
    --out /runs/out --workers "$WORKERS" ${EXTRA_ARGS:-}
echo SCORING_DONE
