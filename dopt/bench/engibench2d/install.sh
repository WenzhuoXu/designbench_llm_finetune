#!/bin/bash
# EngiBench Beams2D / HeatConduction2D evaluation path, pinned to what EngiOpt's
# leaderboard specs are frozen against:
#   EngiBench commit 0a028c03d02b266cb4394968c386e45781f4605b (reports 0.2.0)
#   EngiOpt   commit 9cc4bfa23f926327b96b3269a59dd4399788cff8 (2026-11-25) for the official metric suite
# Re-runnable. Usage: bash install_engibench.sh [WORK_ROOT]
# WORK_ROOT holds env, checkouts, HF cache and images (scratch: trace home is quota-limited).
set -euo pipefail
WORK=${1:-/trace/scratch/biosimmlab/wxu2/dopt_bench}
SCR=${SCR:-/trace/scratch/biosimmlab/wxu2}
ENGIBENCH_PIN=0a028c03d02b266cb4394968c386e45781f4605b
ENGIOPT_PIN=${ENGIOPT_PIN:-9cc4bfa23f926327b96b3269a59dd4399788cff8}
ENV=$WORK/envs/engibench_py310
IMG_DIR=$WORK/images
export PIP_CACHE_DIR=$WORK/cache/pip
export APPTAINER_CACHEDIR=$WORK/cache/apptainer
export APPTAINER_TMPDIR=${TMPDIR:-/tmp}
export HF_HOME=$WORK/data/hf
mkdir -p "$PIP_CACHE_DIR" "$APPTAINER_CACHEDIR" "$IMG_DIR" "$HF_HOME" "$WORK/repo" "$WORK/envs" "$WORK/data/engibench"

module load anaconda3/2023.03-1 2>/dev/null || true
unset PYTHONPATH PYTHONHOME
PY=${PY:-python3}
$PY --version

# 1. EngiOpt checkout at its pin (holds the frozen eval specs and the metric suite)
[ -d "$WORK/repo/EngiOpt" ] || git clone -q https://github.com/IDEALLab/EngiOpt.git "$WORK/repo/EngiOpt"
git -C "$WORK/repo/EngiOpt" checkout -q "$ENGIOPT_PIN"
echo "engiopt commit: $(git -C "$WORK/repo/EngiOpt" rev-parse HEAD)"

# 2. env: CPU torch, EngiOpt (pulls engibench[all] 0.2.0 from PyPI), then force the pinned EngiBench commit
[ -x "$ENV/bin/python" ] || $PY -m venv "$ENV"
P="$ENV/bin/python -m pip"
$P install --upgrade pip 2>&1 | tail -1
$P install --index-url https://download.pytorch.org/whl/cpu torch torchvision 2>&1 | tail -1
$P install -e "$WORK/repo/EngiOpt" 2>&1 | grep -E "^(ERROR|Successfully)" || true
$P install --force-reinstall --no-deps "engibench @ git+https://github.com/IDEALLab/EngiBench.git@$ENGIBENCH_PIN" 2>&1 | tail -1
$P install "engibench[all] @ git+https://github.com/IDEALLab/EngiBench.git@$ENGIBENCH_PIN" 2>&1 | tail -1  # the pin imports every problem, so it needs every extra (napari for thermoelastic3d)
"$ENV/bin/python" - <<'EOF'
import engibench, engiopt, sys
import engibench.problems.thermoelastic2d.v0 as m
from engibench.utils.all_problems import BUILTIN_PROBLEMS; print("problems:", sorted(BUILTIN_PROBLEMS))
assert m.ThermoElastic2D.dataset_id.endswith("_v1"), m.ThermoElastic2D.dataset_id  # EngiOpt CI's own pin check
print("engibench", engibench.__version__, engibench.__file__, "| engiopt", engiopt.__file__, "| python", sys.version.split()[0])
EOF
$P freeze > "$WORK/envs/engibench_py310.freeze.txt"

# 3. HeatConduction2D's simulator: dolfin-adjoint container as a SIF
SIF=$IMG_DIR/pyadjoint_master.sif
if [ ! -s "$SIF" ]; then
  apptainer pull "$SIF" docker://quay.io/dolfinadjoint/pyadjoint:master
fi
ls -la "$SIF"
[ -s "$SIF.sha256" ] || sha256sum "$SIF" > "$SIF.sha256"
cat "$SIF.sha256"
echo INSTALL_OK
