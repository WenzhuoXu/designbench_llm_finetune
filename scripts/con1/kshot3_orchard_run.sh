#!/bin/bash
#SBATCH -p advanced
#SBATCH --gres=gpu:4
#SBATCH -c 64
#SBATCH --mem=600G
#SBATCH -t 1-00:00:00
#SBATCH -J kshot3_orch
# kshot3 on one Orchard advanced 4-GPU node (coordinator 12-01): kshot3_orchard.py gen on GPUs 0-1 (vLLM tensor
# parallel 2, hot LoRA reload per update) and kshot3_orchard.py train on GPUs 2-3 (torchrun, 2 ranks), same recipe and
# stop rules as drc. RUN holds t_start, pool/pool.jsonl and the last drc update dir (adapter + optimizer.pt + DONE);
# the loop resumes at the first update without DONE. Env and weights under /project/community/wxu2 (envs/kshot, hf).
# The trainer waits for $R/GO (written by the watcher once this job is up and drc has been stopped). Copy of
# /project/community/wxu2/kshot3/orchard_run.sh.
set -uo pipefail
W=/project/community/wxu2; R=$W/kshot3; REPO=$W/repo_kshot3; SC=$REPO/scripts/con1; PY=$W/envs/kshot/bin/python
MODEL=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
ADAPTER_IN=${ADAPTER_IN:-$R/xfer/static/kshot2_final}; OPT_IN=${OPT_IN:-}
S=/tmp/wxu2_kshot3; mkdir -p $S $R/logs $R/pool
# the drc state relayed into $R/xfer (coordinator 12-01): static/ (t_start, pool slice for updates 1-31, kshot2_final)
# and uNNN/ (drc update NNN's adapter + sha1 file). Each verified uNNN becomes upd_NNNN/adapter + DONE (no optimizer
# state: Adam restarts here); the loop then resumes at the first update without DONE.
[ -s $R/t_start ] || cp $R/xfer/static/t_start $R/t_start
[ -s $R/pool/pool.jsonl ] || cp $R/xfer/static/pool/pool.jsonl $R/pool/pool.jsonl
for X in $(ls -d $R/xfer/u[0-9][0-9][0-9] 2>/dev/null | sort); do
  N=$((10#$(basename $X | cut -c2-))); U=$(printf "%s/upd_%04d" $R $N)
  [ -e $U/DONE ] && continue
  if (cd $X && sha1sum -c --quiet *.sha1 >/dev/null 2>&1); then
    mkdir -p $U/adapter && cp $X/adapter_config.json $X/adapter_model.safetensors $U/adapter/ && touch $U/DONE \
      && echo "$(date '+%F %T') ingested drc update $N from $X" | tee -a $R/LOG.txt
  else
    echo "$(date '+%F %T') xfer $X fails its sha1 check: not ingested" | tee -a $R/LOG.txt
  fi
done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=$W/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 TMPDIR=$S VLLM_CACHE_ROOT=$S/vllm TRITON_CACHE_DIR=$S/triton
export TORCHINDUCTOR_CACHE_DIR=$S/inductor CUDA_CACHE_PATH=$S/nv VLLM_NO_USAGE_STATS=1 PYTHONPATH=$REPO
# the env's own tools for vLLM / flashinfer JIT builds (job 178540 failed on a missing ninja): the venv bin (ninja) and
# the pip CUDA 13 toolkit (nvcc, headers); the JIT cache on community, not the tight $HOME
# job 178571: flashinfer's JIT of its TP all-reduce (trtllm_mnnvl) failed with the pip toolkit (nvcc 13.4 vs headers
# 13.0, "CUDA compiler and CUDA toolkit headers are incompatible"): flashinfer all-reduce and sampler off (drc runs the
# sampler off too; attention is vLLM's precompiled FLASH_ATTN on both), and the node's own CUDA 13.0 toolkit when present
NV=/usr/local/cuda-13.0; [ -x $NV/bin/nvcc ] || NV=$W/envs/kshot/lib/python3.12/site-packages/nvidia/cu13
export PATH=$W/envs/kshot/bin:$NV/bin:$PATH CUDA_HOME=$NV FLASHINFER_WORKSPACE_BASE=$W/cache/flashinfer
export VLLM_ALLREDUCE_USE_FLASHINFER=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
mkdir -p $W/cache/flashinfer
echo "$(date '+%F %T') orchard_run START job ${SLURM_JOB_ID:-?} on $(hostname) (repo $(cat $REPO/GIT_COMMIT), CUDA_HOME $NV)" | tee -a $R/LOG.txt
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee -a $R/LOG.txt
[ -e $R/STOP ] && { echo "STOP present in $R: $(cat $R/STOP)"; exit 2; }
CUDA_VISIBLE_DEVICES=2,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --standalone \
  --nproc_per_node 2 $SC/kshot3_orchard.py train --rundir $R --model $MODEL --config $REPO/configs/rl/kshot3_drc.yaml \
  --adapter-in $ADAPTER_IN ${OPT_IN:+--opt-in $OPT_IN} > $R/logs/train_${SLURM_JOB_ID:-x}.log 2>&1 &
TRP=$!
CUDA_VISIBLE_DEVICES=0,1 $PY $SC/kshot3_orchard.py gen --rundir $R --model $MODEL --pool $R/pool/pool.jsonl \
  --adapter-in $ADAPTER_IN --hours ${HOURS:-24} > $R/logs/gen_${SLURM_JOB_ID:-x}.log 2>&1
echo "gen exit $?"; [ -e $R/STOP ] || echo "gen ended without STOP" > $R/STOP
wait $TRP; echo "train exit $?"
echo "$(date '+%F %T') orchard_run END: $(cat $R/STOP)" | tee -a $R/LOG.txt
