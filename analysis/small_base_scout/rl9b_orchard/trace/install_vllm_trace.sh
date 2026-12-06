#!/bin/bash
# vLLM for the 9B train-pool episodes on trace A40s (coordinator 12-06 04:00; Orchard GPUs gone until the afternoon).
# vLLM 0.29.0 = the version of Orchard's kshot env, which served Qwen3.5-9B for the 9B chain check and the 27B runs.
# The trace A40 driver is 545.23.08 (CUDA 12.3): the default PyPI wheel brings torch 2.13.0 for CUDA 13 (needs driver
# >= 580), so this installs the release's cu129 variant (vllm-0.29.0+cu129, torch 2.13.0+cu129), which runs on the 545
# driver through CUDA 12 minor-version compatibility. Own venv (python 3.11 of the harness env); harness env untouched.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
V=$S/envs/vllm
WHL=https://github.com/vllm-project/vllm/releases/download/v0.29.0/vllm-0.29.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
export PIP_CACHE_DIR=$S/cache/pip TMPDIR=$S/tmp
mkdir -p $TMPDIR
if [ -d $V ] && ! $V/bin/python -c "import torch, sys; sys.exit(torch.version.cuda != '12.9')" 2>/dev/null; then
  echo "=== $(date '+%F %T') moving the CUDA-13 venv aside to $V.cu13"; rm -rf $V.cu13; mv $V $V.cu13
fi
echo "=== $(date '+%F %T') venv"
[ -x $V/bin/python ] || $S/envs/harness/bin/python -m venv $V
$V/bin/pip install -q --upgrade pip
echo "=== $(date '+%F %T') pip install vllm 0.29.0+cu129 (torch from the cu129 index)"
$V/bin/pip install -q "vllm @ $WHL" --extra-index-url https://download.pytorch.org/whl/cu129
echo "=== $(date '+%F %T') rc=$?"
$V/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
$V/bin/pip list 2>/dev/null | grep -iE '^(torch|triton|flashinfer|xformers|transformers|nvidia-cuda-runtime)' | tr -s ' '
du -sh $V
