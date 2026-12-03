# AgenticBBO-Bench runtime environment. Source this before any bbo.* command.
# Every path can be overridden from the environment (e.g. inside a GPU allocation
# on another cluster: set ABBO_ROOT and ABBO_REPO, rerun install.sh, source this).
: "${ABBO_ROOT:=/trace/scratch/biosimmlab/wxu2/dopt_bench}"
: "${ABBO_REPO:=/trace/home/wxu2/dopt/bench/repo/agentic-bbo}"
: "${ABBO_CODEX_VERSION:=0.153.4}"
export ABBO_ROOT ABBO_REPO ABBO_CODEX_VERSION
export ABBO_ENV="${ABBO_ENV:-$ABBO_ROOT/envs/agenticbbo}"
export ABBO_DATA="${ABBO_DATA:-$ABBO_ROOT/data/agenticbbo}"
export ABBO_RUNS="${ABBO_RUNS:-$ABBO_ROOT/runs/agenticbbo}"
export ABBO_IMAGES="${ABBO_IMAGES:-$ABBO_ROOT/images}"
# Exact export of the pinned commit; the venv's editable install points here.
export ABBO_SRC="${ABBO_SRC:-$ABBO_ENV/src/agentic-bbo}"
export PYTHONDONTWRITEBYTECODE=1
# Caches off /trace/home (coordinator storage rule 12-02); DOPT_BENCH_CACHE moves the root elsewhere.
DOPT_CACHE="${DOPT_BENCH_CACHE:-/trace/scratch/biosimmlab/wxu2/dopt_bench/cache}"
export CONDA_PKGS_DIRS="$DOPT_CACHE/conda_pkgs" PIP_CACHE_DIR="$DOPT_CACHE/pip" XDG_CACHE_HOME="$DOPT_CACHE/xdg"
export APPTAINER_CACHEDIR="$DOPT_CACHE/apptainer" UV_CACHE_DIR="$DOPT_CACHE/uv"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$APPTAINER_CACHEDIR" "$UV_CACHE_DIR"
# `module load python/...` on trace sets PYTHONPATH, which breaks the venv.
unset PYTHONPATH PYTHONHOME
# The docker shim must precede any real docker on PATH; the venv provides python/bbo-score.
export PATH="$ABBO_ENV/shim:$ABBO_ENV/venv/bin:$PATH"
export BBO_DOCKER_SHIM_IMAGES="$ABBO_ENV/shim/images.conf"
# Native Codex ELF used inside the agent container (README: codex-cli 0.153.4).
export BBO_CODEX_BIN="$ABBO_ENV/codex/$ABBO_CODEX_VERSION/codex"
# Host evaluator services (repository defaults; keep them so settings.json matches the official contract).
export ABBO_PLACEMENT_PORT="${ABBO_PLACEMENT_PORT:-8070}"
export ABBO_DBTUNE_PORT="${ABBO_DBTUNE_PORT:-8090}"
export BBOPLACE_BASE_URL="http://127.0.0.1:$ABBO_PLACEMENT_PORT"
export AGENTBBO_HTTP_SURROGATE_BASE_URL="http://127.0.0.1:$ABBO_DBTUNE_PORT"
export BBO_DBTUNE_ASSETS="$ABBO_DATA/dbtune_assets"
