#!/bin/bash
# Build the held-out EngiBench problem records (EngiOpt spec v2 draws, witnesses, reading0),
# run the one-sample check on each family, and run EngiOpt's official scorer once.
set -euo pipefail
WORK=${WORK:-/trace/scratch/biosimmlab/wxu2/dopt_bench}
module load anaconda3/2023.03-1 2>/dev/null || true
unset PYTHONPATH PYTHONHOME
export HF_HOME=$WORK/data/hf CONTAINER_RUNTIME=apptainer OMP_NUM_THREADS=1 MPLBACKEND=Agg
# Caches off /trace/home (coordinator storage rule 12-02). Set after any `module load`:
# trace's anaconda3 module exports CONDA_PKGS_DIRS='$HOME/.conda/pkgs/' unexpanded.
DOPT_CACHE=${DOPT_BENCH_CACHE:-$WORK/cache}
export CONDA_PKGS_DIRS=$DOPT_CACHE/conda_pkgs PIP_CACHE_DIR=$DOPT_CACHE/pip XDG_CACHE_HOME=$DOPT_CACHE/xdg APPTAINER_CACHEDIR=$DOPT_CACHE/apptainer UV_CACHE_DIR=$DOPT_CACHE/uv
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$APPTAINER_CACHEDIR" "$UV_CACHE_DIR"
export PYTHONPATH=$WORK/code
PY=$WORK/envs/engibench_py310/bin/python
OUT=$WORK/data/engibench
RUN=$WORK/runs/engibench
HCW=$RUN/hc2d_work
SIF=$WORK/images/pyadjoint_master.sif
mkdir -p "$OUT" "$RUN" "$HCW"
cd "$RUN"

STEP=${STEP:-all}
if [[ $STEP == all || $STEP == beams ]]; then
  $PY -m dopt.bench.engibench2d.problems --family engibench_beams2d --out "$OUT"
  $PY -m dopt.bench.engibench2d.check --records "$OUT/engibench_beams2d_v2.jsonl" > "$RUN/check_beams2d.txt"
  cat "$RUN/check_beams2d.txt"
  # official EngiOpt scorer on one set of 50 designs: design #0 of every draw (the uniform start)
  $PY - "$OUT/engibench_beams2d_v2.jsonl" "$RUN/design0_beams2d.npz" <<'EOF'
import json, sys, numpy as np
from dopt.bench.engibench2d.env import decode_design
recs = [json.loads(l) for l in open(sys.argv[1])]
recs.sort(key=lambda r: r["source"]["draw"])
np.savez(sys.argv[2], designs=np.stack([decode_design(r["design0"])["rho"] for r in recs]))
EOF
  $PY -m dopt.bench.engibench2d.official --family engibench_beams2d --designs "$RUN/design0_beams2d.npz" --out "$RUN/official_design0_beams2d.json"
fi
if [[ $STEP == all || $STEP == hc2d ]]; then
  $PY -m dopt.bench.engibench2d.problems --family engibench_heatconduction2d --out "$OUT" --workers ${WORKERS:-8} --workdir "$HCW" --sif "$SIF"
  $PY -m dopt.bench.engibench2d.check --records "$OUT/engibench_heatconduction2d_v2.jsonl" --workdir "$HCW/check" --sif "$SIF" > "$RUN/check_heatconduction2d.txt"
  cat "$RUN/check_heatconduction2d.txt"
  $PY - "$OUT/engibench_heatconduction2d_v2.jsonl" "$RUN/design0_heatconduction2d.npz" <<'EOF'
import json, sys, numpy as np
from dopt.bench.engibench2d.env import decode_design
recs = [json.loads(l) for l in open(sys.argv[1])]
recs.sort(key=lambda r: r["source"]["draw"])
np.savez(sys.argv[2], designs=np.stack([decode_design(r["design0"])["rho"] for r in recs]))
EOF
  mkdir -p "$HCW/official" && ln -sfn "$SIF" "$HCW/official/pyadjoint_master.sif"
  $PY -m dopt.bench.engibench2d.official --family engibench_heatconduction2d --designs "$RUN/design0_heatconduction2d.npz" --out "$RUN/official_design0_heatconduction2d_cheap.json" --cheap --workdir "$HCW/official"
fi
echo SAMPLE_OK
