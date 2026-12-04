#!/bin/bash
#SBATCH -p general
#SBATCH --qos=general_qos
#SBATCH -A ccm
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -J dopt_ninja_jit
#SBATCH -o /home/wxu2/envkit/logs/ninja_jit_%j.out
# B1's 15:15 crash path inside the dopt_b1 image v3, with an empty FlashInfer cache: vLLM's FlashInfer all-reduce
# (TP > 1) calls flashinfer.comm.trtllm_mnnvl_ar.get_trtllm_mnnvl_comm_module() -> gen_trtllm_mnnvl_comm_module()
# .build_and_load() -> jit/cpp_ext.py run_ninja. Here the same call, on an H100, through the switch-over's dopt-env.
set -uo pipefail
W=/project/community/wxu2
IMG=$W/images/dopt_b1_20261203_v3.sqsh
S=/tmp/wxu2_ninja_$SLURM_JOB_ID; rm -rf $S; mkdir -p $S/tmp
export NVIDIA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all} NVIDIA_DRIVER_CAPABILITIES=compute,utility
srun --ntasks=1 --cpus-per-task=${SLURM_CPUS_ON_NODE:-1} --container-image=$IMG \
     --container-mounts=$W:$W,/tmp:/tmp,$HOME:$HOME --no-container-remap-root \
     /opt/dopt/bin/dopt-env bash -c "export FLASHINFER_WORKSPACE_BASE=$S/fi TMPDIR=$S/tmp; unset PYTHONPATH LD_LIBRARY_PATH; \
       echo PATH=\$PATH; echo ninja \$(command -v ninja) \$(ninja --version); echo nvcc \$(command -v nvcc); echo CUDA_HOME=\${CUDA_HOME:-}; \
       python -c '
import time, torch
t0 = time.time()
from flashinfer.comm.trtllm_mnnvl_ar import get_trtllm_mnnvl_comm_module
m = get_trtllm_mnnvl_comm_module()
print(\"JIT_OK trtllm_mnnvl comm module built and loaded in %.0f s on %s: %s\" % (time.time() - t0, torch.cuda.get_device_name(0), type(m).__name__))
'"
echo "rc $?"
echo "===== built in the empty cache"; find $S/fi -name '*.so' | sed "s|$S/fi/||"; find $S/fi -name build.ninja | sed "s|$S/fi/||"
rm -rf $S
