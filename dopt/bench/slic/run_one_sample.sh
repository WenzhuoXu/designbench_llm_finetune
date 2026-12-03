#!/bin/bash
# One-sample run of the released SLIC evaluation path on CPU (no model): `slic check` (packages + one real simulation),
# one_sample.py on a standard IID task (65 nm) and a node task (22 nm PTM card), and `slic eval --dry-run` for every
# Qwen3.8-27B eval config (resolves the official command line without a GPU).
# Usage: bash run_one_sample.sh [RESPONSE_FILE]   (RESPONSE_FILE: optional turn-1 reply for the IID task)
set -euo pipefail
# Caches off /trace/home (coordinator storage rule 12-02); set after any `module load`.
DOPT_CACHE=${DOPT_BENCH_CACHE:-/trace/scratch/biosimmlab/wxu2/dopt_bench/cache}
export CONDA_PKGS_DIRS=$DOPT_CACHE/conda_pkgs PIP_CACHE_DIR=$DOPT_CACHE/pip XDG_CACHE_HOME=$DOPT_CACHE/xdg APPTAINER_CACHEDIR=$DOPT_CACHE/apptainer UV_CACHE_DIR=$DOPT_CACHE/uv
S=${SLIC_STORE:-/trace/scratch/biosimmlab/wxu2/dopt_bench}
ENV=$S/envs/slic
REPO=$S/repo/slic-agent
CFG=$S/scripts/slic/configs
export SLIC_REPO=$REPO SLIC_RUNS=$S/runs/slic QWEN38_27B_PATH=${QWEN38_27B_PATH:-/path/to/Qwen3.8-27B}
export PATH=$ENV/bin:$PATH PYTHONNOUSERSITE=1 HF_HOME=${HF_HOME:-/trace/scratch/biosimmlab/wxu2/dopt_bench/cache/hf}
unset PYTHONPATH PYTHONHOME CIRCUITOP_DISABLE_THINKING
OUT=$SLIC_RUNS/one_sample
mkdir -p "$OUT"
cd "$REPO"
echo "== $(date -Is) $(hostname) ngspice=$(command -v ngspice) slic=$(command -v slic)"

echo "== slic check (repo entry point: packages, simulator, one reset simulation of standard/test_iid row 0)"
slic check --tasks data/standard/test_iid.parquet || echo "slic check exit $?"

RESP=()
if [ $# -ge 1 ]; then RESP=(--response-file "$1"); fi
echo "== one_sample.py: standard/test_iid.parquet row 0, 65nm"
python "$S/scripts/slic/one_sample.py" --tasks data/standard/test_iid.parquet --index 0 --tech-node 65nm \
    --out "$OUT/standard_iid_0" "${RESP[@]}"
echo "== one_sample.py: nodes/test_ood_22nm.parquet row 0, 22nm"
python "$S/scripts/slic/one_sample.py" --tasks data/nodes/test_ood_22nm.parquet --index 0 --tech-node 22nm \
    --out "$OUT/test_ood_22nm_0"

echo "== slic eval --dry-run (official command per cohort)"
slic eval --config "$CFG/eval/qwen3.8_27b_standard_iid.yaml" --dry-run
slic eval --config "$CFG/eval/qwen3.8_27b_standard_ood.yaml" --dry-run
for n in 22nm 32nm 45nm 90nm 130nm; do
  slic eval --config "$CFG/eval/qwen3.8_27b_node_ood.yaml" --tasks "data/nodes/test_ood_$n.parquet" --set tech_node=$n \
      --set run_tag=qwen3.8_27b_think_test_ood_$n --set output_dir=$SLIC_RUNS/qwen3.8_27b_think_test_ood_$n --dry-run | tail -2
  slic eval --config "$CFG/eval/qwen3.8_27b_node_validation.yaml" --tasks "data/nodes/validation_$n.parquet" --set tech_node=$n \
      --set run_tag=qwen3.8_27b_think_validation_$n --set output_dir=$SLIC_RUNS/qwen3.8_27b_think_validation_$n --dry-run | tail -2
done
echo RUN_OK
