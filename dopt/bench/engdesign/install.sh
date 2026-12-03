#!/bin/bash
# EngDesign-Open environment on trace (no docker): an Apptainer image built from the
# repo's own Dockerfile recipe (same base image, same apt packages, same pip pins).
#
# Run as a CPU job (it pulls ~GBs and installs octave/iverilog), e.g.
#   sbatch -p cpuonly-debug -c 8 --mem=32G -t 02:00:00 install.sh
# (on trace the build took ~2 min; image 1.08 GB)
# Re-runnable: skips the build when the image exists (FORCE=1 rebuilds).
# On another cluster: set BENCH / IMG_DIR / cache dirs, or just copy engdesign.sif.
set -euo pipefail

BENCH=${BENCH:-/trace/home/wxu2/dopt/bench}         # scripts/notes only (25 GB home quota)
SCR=${SCR:-/trace/scratch/biosimmlab/wxu2/dopt_bench}  # envs, images, runs
REPO=${REPO:-$BENCH/repo/EngDesign}                 # git clone, HEAD c8ec338
ENV=${ENV:-$SCR/envs/engdesign}                     # def file, manifest, image
IMG_DIR=${IMG_DIR:-$ENV}
SIF=$IMG_DIR/engdesign.sif
# Caches off /trace/home (coordinator storage rule 12-02); DOPT_BENCH_CACHE moves the root elsewhere.
DOPT_CACHE=${DOPT_BENCH_CACHE:-/trace/scratch/biosimmlab/wxu2/dopt_bench/cache}
export CONDA_PKGS_DIRS=$DOPT_CACHE/conda_pkgs PIP_CACHE_DIR=$DOPT_CACHE/pip XDG_CACHE_HOME=$DOPT_CACHE/xdg
export APPTAINER_CACHEDIR=$DOPT_CACHE/apptainer UV_CACHE_DIR=$DOPT_CACHE/uv
mkdir -p "$CONDA_PKGS_DIRS" "$XDG_CACHE_HOME" "$UV_CACHE_DIR"
unset PYTHONPATH PYTHONHOME   # trace modules set these; they must not leak into the build

mkdir -p "$ENV" "$IMG_DIR" "$APPTAINER_CACHEDIR" "$PIP_CACHE_DIR"
echo "repo HEAD: $(git -C "$REPO" rev-parse HEAD)"

# Build sandbox on node-local /tmp when it is large enough (fakeroot + NFS is fragile).
avail_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
if [ "${avail_gb:-0}" -ge 40 ]; then
  export APPTAINER_TMPDIR=/tmp/${USER}-engdesign-build
else
  export APPTAINER_TMPDIR=/trace/scratch/biosimmlab/wxu2/dopt_bench/tmp/engdesign-build
fi
mkdir -p "$APPTAINER_TMPDIR"
echo "APPTAINER_TMPDIR=$APPTAINER_TMPDIR (/tmp avail ${avail_gb}G)"

cp "$REPO/docker_requirements.txt" "$ENV/docker_requirements.txt"

# Definition file = the repo's Dockerfile translated line by line.
# Differences: the repo is bind-mounted at /app at run time instead of COPY'd into the
# image (the README also mounts it over /app); pip uses --no-cache-dir.
cat > "$ENV/engdesign.def" <<EOF
Bootstrap: docker
From: cyberbotics/webots:R2023b-ubuntu22.04

%files
    $ENV/docker_requirements.txt /opt/engdesign/docker_requirements.txt

%post
    export DEBIAN_FRONTEND=noninteractive
    apt-get update && apt-get install -y \\
        python3 \\
        python3-pip \\
        xvfb \\
        libxcb-cursor0 \\
        libxcb-keysyms1 \\
        libxcb-xinerama0 \\
        libxcb-icccm4 \\
        libxcb-image0 \\
        libxcb-render-util0 \\
        libxcb-util1 \\
        libxkbcommon-x11-0 \\
        libxrender1 \\
        iverilog \\
        octave
    pip3 install --no-cache-dir -r /opt/engdesign/docker_requirements.txt
    mkdir -p /app

%environment
    export WEBOTS_HEADLESS=1

%runscript
    exec python3 "\$@"
EOF

if [ ! -s "$SIF" ] || [ "${FORCE:-0}" = 1 ]; then
  apptainer build --fakeroot --force "$SIF" "$ENV/engdesign.def"
fi
[ "$SIF" = "$ENV/engdesign.sif" ] || ln -sfn "$SIF" "$ENV/engdesign.sif"
rm -rf "$APPTAINER_TMPDIR"
# Documented home paths -> scratch (best effort: fails while the home quota is full).
mkdir -p "$SCR/runs/engdesign"
ln -sfn "$ENV" "$BENCH/envs/engdesign" 2>/dev/null || echo "note: could not link $BENCH/envs/engdesign"
ln -sfn "$SCR/runs/engdesign" "$BENCH/runs/engdesign" 2>/dev/null || echo "note: could not link $BENCH/runs/engdesign"

# Manifest of what actually got installed (transitive pip deps are unpinned upstream).
apptainer exec --cleanenv "$SIF" bash -c '
  echo "== os";       grep PRETTY_NAME /etc/os-release
  echo "== python";   python3 --version
  echo "== webots";   cat /usr/local/webots/resources/version.txt 2>/dev/null || ls /usr/local/webots
  echo "== iverilog"; iverilog -V 2>&1 | head -1
  echo "== octave";   octave-cli --version 2>&1 | head -1
  echo "== xvfb";     command -v xvfb-run
  echo "== pip freeze"; pip3 freeze
' > "$ENV/manifest.txt" 2>&1
cat "$ENV/manifest.txt"
ls -la "$SIF"
echo "INSTALL_OK"
