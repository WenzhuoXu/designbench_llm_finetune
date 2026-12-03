#!/bin/bash
# vLLM 0.29.0 built for CUDA 12.9 (the release's +cu129 wheel) with torch 2.13.0+cu129: trace's A40 nodes
# run driver 545.23 (CUDA 12.3), too old for the CUDA 13 vLLM image; CUDA 12.x minor-version compatibility
# covers a 12.9 runtime on a 12.3 driver.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
E=$S/scout/env/vllm_cu129
export PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg TMPDIR=$S/tmp
unset PYTHONPATH PYTHONHOME
mkdir -p $TMPDIR
rm -rf $E
$S/envs/harness/bin/python -m venv $E || exit 2
P=$E/bin/python
$P -m pip install -q -U pip 2>&1 | tail -1
$P -m pip install -q "torch==2.13.0" --index-url https://download.pytorch.org/whl/cu129 2>&1 | tail -2
$P -m pip install -q "https://github.com/vllm-project/vllm/releases/download/v0.29.0/vllm-0.29.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
   --extra-index-url https://download.pytorch.org/whl/cu129 2>&1 | tail -3
$P -c "import torch, vllm, transformers; print('torch', torch.__version__, torch.version.cuda, '| vllm', vllm.__version__, '| transformers', transformers.__version__)"
$P -m pip freeze > $E.freeze.txt
du -sh $E
