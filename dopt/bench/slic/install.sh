#!/bin/bash
# SLIC (arXiv 2611.13452) released evaluator: the environment of the repository's environment.yml
# (conda-forge python 3.12.14, pip 26.2.1, ngspice 41; the pinned Python set of requirements.txt; the repo editable),
# the slic-data task sets at a pinned dataset revision (SHA256SUMS-verified) and the PTM model cards.
#
# Usage:  bash install.sh [--profile cpu|gpu] [--hopper]
#   cpu  (default; what runs on trace): requirements.txt minus the CUDA-only packages (vllm, flash-attn, causal-conv1d,
#        flashinfer, triton, nvidia-*, cuda-*, fla, quack, cutlass, tvm-ffi), torch/torchvision/torchaudio at the same
#        versions from the PyTorch CPU index; every pin installed --no-deps (requirements.txt is a full freeze).
#        Enough for `slic check`, `slic solve` (model behind an OpenAI-compatible endpoint) and the CircuitOp env.
#   gpu  exactly environment.yml: pip install -r requirements.txt (with deps) + pip install -e . ; needed by `slic eval`,
#        which loads the checkpoint into an in-process vLLM 0.19.1 engine (Linux x86_64, CUDA 12, Python 3.12 wheels).
#   --hopper  also `pip install --no-deps -r requirements-hopper.txt` (triton 3.7.1; README: H100/H200 only).
#
# Paths (override by env var): SLIC_STORE holds repo/, envs/, data/, runs/ (default: trace scratch, because the 25 GB
# trace home is full); BENCH_ROOT (default /trace/home/wxu2/dopt/bench) gets symlinks {repo/slic-agent, envs/slic,
# data/slic, runs/slic} -> SLIC_STORE when the two differ; caches go to $SLIC_STORE/cache (BENCH_CACHE). Elsewhere set SLIC_STORE=BENCH_ROOT=<dir>.
# Pins (override by env var): SLIC_COMMIT, SLIC_DATA_REVISION.
# Needs: git, curl, a conda (on trace: module anaconda3/2023.03-1; elsewhere set CONDA_MODULE or put conda on PATH),
# internet access to github.com, conda.anaconda.org, pypi.org, download.pytorch.org, huggingface.co.
set -euo pipefail

PROFILE=cpu
HOPPER=0
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE=$2; shift 2 ;;
    --hopper) HOPPER=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$PROFILE" in cpu|gpu) ;; *) echo "--profile must be cpu or gpu" >&2; exit 2 ;; esac

ROOT=${BENCH_ROOT:-/trace/home/wxu2/dopt/bench}
SCR=${SCR:-/trace/scratch/biosimmlab/wxu2}
STORE=${SLIC_STORE:-$SCR/dopt_bench}
REPO=$STORE/repo/slic-agent
ENV=$STORE/envs/slic
DATA=$STORE/data/slic
RUNS=$STORE/runs/slic
SLIC_COMMIT=${SLIC_COMMIT:-6f266231252c6462d7785a879ed1b728b3edd900}            # slic-agent HEAD 2026-12-01
SLIC_DATA_REVISION=${SLIC_DATA_REVISION:-55645752eee51f059a71dc3c248608814dc428ac}   # slic-data, lastModified 2026-12-01
CONDA_MODULE=${CONDA_MODULE:-anaconda3/2023.03-1}

CACHE=${BENCH_CACHE:-$STORE/cache}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$CACHE/pip}
export HF_HOME=${HF_HOME:-$CACHE/hf}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$CACHE/xdg}   # conda notices etc. stay off home
export CONDA_REGISTER_ENVS=false CONDA_NUMBER_CHANNEL_NOTICES=0
export PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$XDG_CACHE_HOME" "$(dirname "$ENV")" "$DATA" "$RUNS" "$(dirname "$REPO")"
echo "[install] profile=$PROFILE hopper=$HOPPER store=$STORE env=$ENV data=$DATA host=$(hostname) $(date -Is)"

# ---------------------------------------------------------------- 1. repository at the pinned commit
if [ ! -d "$REPO/.git" ]; then
  git clone -q https://github.com/slic-agent/slic-agent.git "$REPO"
fi
if [ "$(git -C "$REPO" rev-parse HEAD)" != "$SLIC_COMMIT" ]; then
  git -C "$REPO" fetch -q origin "$SLIC_COMMIT" 2>/dev/null || git -C "$REPO" fetch -q origin
  git -C "$REPO" checkout -q "$SLIC_COMMIT"
fi
echo "[install] slic-agent commit: $(git -C "$REPO" rev-parse HEAD)"
if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
  echo "[install] WARNING: tracked files modified in $REPO:"; git -C "$REPO" status --short --untracked-files=no
fi

# ---------------------------------------------------------------- 2. conda env: python, pip, ngspice (environment.yml)
if type module >/dev/null 2>&1; then module load "$CONDA_MODULE" 2>/dev/null || true; fi
unset PYTHONPATH PYTHONHOME   # a loaded python module's PYTHONPATH breaks the env's pip
# Set after the module load, unconditionally: trace's anaconda3 module exports CONDA_PKGS_DIRS='$HOME/.conda/pkgs/'
# unexpanded, which conda then creates as a literal '$HOME' folder under the working directory.
# Caches off /trace/home (coordinator storage rule 12-02), all set unconditionally here.
export CONDA_PKGS_DIRS=$CACHE/conda_pkgs PIP_CACHE_DIR=$CACHE/pip XDG_CACHE_HOME=$CACHE/xdg APPTAINER_CACHEDIR=$CACHE/apptainer UV_CACHE_DIR=$CACHE/uv
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$APPTAINER_CACHEDIR" "$UV_CACHE_DIR"
command -v conda >/dev/null 2>&1 || { echo "[install] no conda on PATH" >&2; exit 1; }
echo "[install] conda: $(conda --version) at $(command -v conda)"
if [ ! -x "$ENV/bin/python" ] || [ ! -x "$ENV/bin/ngspice" ]; then
  [ -d "$ENV" ] && [ -z "$(ls -A "$ENV")" ] && rmdir "$ENV"
  conda create -y -q -p "$ENV" --override-channels -c conda-forge python=3.12.14 pip=26.2.1 ngspice=41
fi
PY=$ENV/bin/python
"$PY" --version
"$ENV/bin/ngspice" -v 2>&1 | grep -i ngspice | head -2 || true

# ---------------------------------------------------------------- 3. Python packages
REQ=$REPO/requirements.txt
if [ "$PROFILE" = gpu ]; then
  "$PY" -m pip install -r "$REQ"
  "$PY" -m pip install -e "$REPO"
  if [ "$HOPPER" = 1 ]; then "$PY" -m pip install --no-deps -r "$REPO/requirements-hopper.txt"; fi
else
  GPU_RE='^(torch|torchvision|torchaudio|vllm|flash-attn|causal-conv1d|flashinfer-[a-z]+|triton|nvidia-[a-z0-9-]+|cuda-[a-z]+|fla-core|flash-linear-attention|quack-kernels|apache-tvm-ffi|torch-c-dlpack-ext)( |=|@|$)'
  { grep -v -E '^\s*(#|$)' "$REQ" | grep -v -E "$GPU_RE"; grep -E '^nvidia-ml-py==' "$REQ"; } > "$ENV/requirements-cpu.txt"
  echo "[install] cpu profile: $(wc -l < "$ENV/requirements-cpu.txt") of $(grep -c -v -E '^\s*(#|$)' "$REQ") pinned packages; left out:"
  grep -v -E '^\s*(#|$)' "$REQ" | grep -E "$GPU_RE" | grep -v '^nvidia-ml-py==' | sed 's/ @ .*//' | tr '\n' ' '; echo
  "$PY" -m pip install -q --no-deps -r "$ENV/requirements-cpu.txt"
  "$PY" -m pip install -q --no-deps --index-url https://download.pytorch.org/whl/cpu \
      torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0
  "$PY" -m pip install -q --no-deps -e "$REPO"
fi
"$PY" -m pip check > "$ENV/pip-check.txt" 2>&1 || true
echo "[install] pip check: $(wc -l < "$ENV/pip-check.txt") line(s) in $ENV/pip-check.txt"
"$PY" -m pip freeze > "$ENV/freeze.$PROFILE.txt"

# ---------------------------------------------------------------- 4. slic-data at the pinned revision + PTM cards
"$PY" - "$DATA" "$SLIC_DATA_REVISION" <<'EOF'
import sys
from huggingface_hub import snapshot_download
local, rev = sys.argv[1], sys.argv[2]
p = snapshot_download(repo_id="slic-agent/slic-data", repo_type="dataset", local_dir=local, revision=rev)
print("[install] slic-data", rev, "->", p)
EOF
(cd "$DATA" && sha256sum --quiet -c SHA256SUMS) && echo "[install] slic-data SHA256SUMS: all files OK"
echo "$SLIC_DATA_REVISION" > "$DATA/REVISION"
# the configs read repo-relative data/<family>/...; point data/ at the download (data/ is git-ignored)
if [ -e "$REPO/data" ] && [ ! -L "$REPO/data" ]; then echo "[install] $REPO/data exists and is not a link" >&2; exit 1; fi
ln -sfn "$DATA" "$REPO/data"
# the node cards go next to the 65 nm card, as `slic data --cards` does
for c in "$DATA"/ptm-cards/*.scs; do
  dst="$REPO/circuit/dataset/$(basename "$c")"
  if [ -f "$dst" ] && cmp -s "$c" "$dst"; then continue; fi
  if git -C "$REPO" ls-files --error-unmatch "circuit/dataset/$(basename "$c")" >/dev/null 2>&1; then
    echo "[install] NOTE: $(basename "$c") differs from the tracked copy; keeping the repository's file"; continue
  fi
  cp -p "$c" "$dst"
done
ls -la "$REPO/circuit/dataset"

# ---------------------------------------------------------------- 5. manifest
"$PY" - "$DATA" <<'EOF' | tee "$DATA/MANIFEST.cohorts.txt"
import sys, glob, os
import pyarrow.parquet as pq
root = sys.argv[1]
for f in sorted(glob.glob(os.path.join(root, "*", "*.parquet"))):
    print(f"{os.path.relpath(f, root):40s} {pq.ParquetFile(f).metadata.num_rows:6d} rows")
EOF
{
  echo "slic-agent commit: $(git -C "$REPO" rev-parse HEAD)"
  echo "slic-data revision: $SLIC_DATA_REVISION"
  echo "profile: $PROFILE (hopper=$HOPPER)"
  echo "python: $("$PY" --version 2>&1)"
  echo "ngspice: $("$ENV/bin/ngspice" -v 2>&1 | grep -i 'ngspice-' | head -1 | tr -s ' *' ' ')"
  echo "torch: $("$PY" -c 'import torch; print(torch.__version__)' 2>&1)"
  echo "installed: $(date -Is) on $(hostname)"
} > "$ENV/MANIFEST.txt"
cat "$ENV/MANIFEST.txt"

# ---------------------------------------------------------------- 6. documented paths under BENCH_ROOT -> SLIC_STORE
if [ "$(readlink -f "$ROOT")" != "$(readlink -f "$STORE")" ]; then
  for pair in "repo/slic-agent:$REPO" "envs/slic:$ENV" "data/slic:$DATA" "runs/slic:$RUNS"; do
    link=$ROOT/${pair%%:*}; target=${pair#*:}
    mkdir -p "$(dirname "$link")"
    if [ -L "$link" ] || [ ! -e "$link" ]; then ln -sfn "$target" "$link"; else echo "[install] NOTE: $link is not a link; left as is"; fi
  done
fi
echo "[install] activate with: export PATH=$ENV/bin:\$PATH  (slic and ngspice are in $ENV/bin)"
echo INSTALL_OK
