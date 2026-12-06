#!/bin/bash
# vLLM for the 9B train-pool episodes on trace A40s (coordinator 12-06 04:00; Orchard GPUs gone until the afternoon).
# vLLM 0.29.0 = the version of Orchard's kshot env, which served Qwen3.5-9B for the 9B chain check and the 27B runs.
# Own venv (python 3.11 of the harness env); the harness env itself is not touched.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
V=$S/envs/vllm
export PIP_CACHE_DIR=$S/cache/pip TMPDIR=$S/tmp
mkdir -p $TMPDIR
echo "=== $(date '+%F %T') venv"
[ -x $V/bin/python ] || $S/envs/harness/bin/python -m venv $V
$V/bin/pip install -q --upgrade pip
echo "=== $(date '+%F %T') pip install vllm==0.29.0"
$V/bin/pip install -q vllm==0.29.0
echo "=== $(date '+%F %T') rc=$?"
$V/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
du -sh $V
