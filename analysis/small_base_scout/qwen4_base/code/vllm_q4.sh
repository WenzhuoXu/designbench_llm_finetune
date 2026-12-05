#!/bin/bash
# Qwen4 measurement (coordinator 12-05): run a command from the vllm/vllm-openai:qwen4 image (amd64 digest
# sha256:5db74326..., vLLM f247de72, torch 2.14.0+cu132 with sm_120, flashinfer 0.7.6 with CAKE) on drc without docker:
# the image's root filesystem ($Q/image/rootfs, pull_image.py) under bubblewrap in an unprivileged user namespace.
#   - the host driver's (615.71.09) user-space libraries are bound read-only into /usr/local/nvidia/lib64, first on the
#     image's LD_LIBRARY_PATH (what nvidia-container-toolkit injects; VLLM_ENABLE_CUDA_COMPATIBILITY=0 in the image);
#     their .so.1 links are made once inside the rootfs directory (the rootfs is a bind of a host directory);
#   - all /dev/nvidia* nodes are bound and CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 selects GPU 4, as every
#     drc job does (GPU_SEL overrides; "none" binds no GPU node, for CPU-only checks);
#   - host network (vLLM binds 127.0.0.1), image environment + caches and HOME under $Q, HF offline.
# usage: vllm_q4.sh <command...>        e.g. vllm_q4.sh vllm serve <model> ...   or   vllm_q4.sh python3 -c ...
set -uo pipefail
Q=/storage/wxu/qwen4; ROOT=$Q/image/rootfs
NV=/usr/lib/x86_64-linux-gnu; DRV=615.71.09; L64=/usr/local/nvidia/lib64
[ -x $ROOT/usr/local/bin/vllm ] || { echo "vllm_q4.sh: rootfs $ROOT missing"; exit 90; }
mkdir -p $Q/tmp $Q/home $Q/cache/{vllm,triton,inductor,nv,flashinfer} $ROOT$L64
LIBS=(libcuda libcudadebugger libnvidia-ml libnvidia-ptxjitcompiler libnvidia-nvvm libnvidia-gpucomp libnvidia-allocator libnvidia-cfg)
for l in "${LIBS[@]}"; do
  [ -e $NV/$l.so.$DRV ] || continue
  [ -e $ROOT$L64/$l.so.$DRV ] || : > $ROOT$L64/$l.so.$DRV          # mount target for the host file
  ln -sfn $l.so.$DRV $ROOT$L64/$l.so.1
done
ln -sfn libcuda.so.1 $ROOT$L64/libcuda.so; ln -sfn libnvidia-nvvm.so.$DRV $ROOT$L64/libnvidia-nvvm.so.4
[ -e $ROOT/usr/bin/nvidia-smi ] || : > $ROOT/usr/bin/nvidia-smi
B=(bwrap --die-with-parent --bind $ROOT / --dev /dev --proc /proc --ro-bind /sys /sys --bind /dev/shm /dev/shm
   --bind $Q/tmp /tmp --bind /storage/wxu/huggingface /storage/wxu/huggingface --bind $Q $Q
   --ro-bind /usr/bin/nvidia-smi /usr/bin/nvidia-smi)
for l in "${LIBS[@]}"; do [ -e $NV/$l.so.$DRV ] && B+=(--ro-bind $NV/$l.so.$DRV $L64/$l.so.$DRV); done
if [ "${GPU_SEL:-4}" != none ]; then
  for d in /dev/nvidia[0-9] /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset /dev/nvidia-caps; do
    [ -e $d ] && B+=(--dev-bind $d $d)
  done
fi
E=(--clearenv)
while IFS= read -r kv; do E+=(--setenv "${kv%%=*}" "${kv#*=}"); done < <(
  /usr/bin/python3 -I -c "import json; [print(e) for e in json.load(open('$Q/image/config.json'))['config']['Env']]")
E+=(--setenv HOME $Q/home --setenv TMPDIR /tmp --setenv HF_HOME /storage/wxu/huggingface --setenv HF_HUB_OFFLINE 1
    --setenv TRANSFORMERS_OFFLINE 1 --setenv VLLM_NO_USAGE_STATS 1 --setenv DO_NOT_TRACK 1
    --setenv VLLM_CACHE_ROOT $Q/cache/vllm --setenv TRITON_CACHE_DIR $Q/cache/triton
    --setenv TORCHINDUCTOR_CACHE_DIR $Q/cache/inductor --setenv CUDA_CACHE_PATH $Q/cache/nv
    --setenv FLASHINFER_WORKSPACE_BASE $Q/cache/flashinfer --setenv OMP_NUM_THREADS 8 --setenv PYTHONUNBUFFERED 1
    --setenv VLLM_USE_RUST_FRONTEND 0 --setenv CUDA_DEVICE_ORDER PCI_BUS_ID
    --setenv CUDA_VISIBLE_DEVICES "$( [ "${GPU_SEL:-4}" = none ] && echo "" || echo ${GPU_SEL:-4} )")
for kv in ${EXTRA_ENV:-}; do E+=(--setenv "${kv%%=*}" "${kv#*=}"); done
exec "${B[@]}" "${E[@]}" --chdir /vllm-workspace -- "$@"
