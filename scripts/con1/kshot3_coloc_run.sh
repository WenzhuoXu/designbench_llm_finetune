#!/bin/bash
#SBATCH -p advanced
#SBATCH --gres=gpu:4
#SBATCH -c 64
#SBATCH --mem=600G
#SBATCH -t 1-00:00:00
#SBATCH -J kshot3_coloc
# kshot3 colocated on one Orchard node (coordinator 12-01, C1 + C2): kshot3_coloc.py gen (one vLLM engine, TP = NG,
# graphs on, sleep level 1) and kshot3_coloc.py train (torchrun, NG ranks, offload to pinned CPU) take turns on the same
# NG GPUs. Same recipe, stop rules and t_start budget as before; resumes at the first update without DONE (its
# optimizer.pt). In-job signals live in RUN/ctl_<job>/ (a STOP there ends this job's gen and trainer); RUN/STOP is
# written only when the run itself is over (a stop rule, the time budget), and then no new job starts. Any other
# RUN/STOP (e.g. left by the 2+2 layout's tail) is moved aside. Env: NG (default 4), RUN (default the kshot3 run dir), CHECK="--max-updates 2
# --prompts-per-update 2 --budget 300 --answer-tokens 300" for a short check of the same path.
# Copy of /project/community/wxu2/kshot3/coloc_run.sh.
set -uo pipefail
W=/project/community/wxu2; R=${RUN:-$W/kshot3}; REPO=$W/repo_kshot3c; SC=$REPO/scripts/con1; PY=$W/envs/kshot/bin/python
MODEL=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
NG=${NG:-4}; ADAPTER_IN=${ADAPTER_IN:-$R/xfer/static/kshot2_final}; CHECK=${CHECK:-}
J=${SLURM_JOB_ID:-x}; CTL=$R/ctl_$J; S=/tmp/wxu2_kshot3c_$J; mkdir -p $S $R/logs $R/pool $CTL
GPUS=$(seq -s, 0 $((NG - 1)))
[ -s $R/t_start ] || cp $R/xfer/static/t_start $R/t_start
[ -s $R/pool/pool.jsonl ] || cp $R/xfer/static/pool/pool.jsonl $R/pool/pool.jsonl
if [ -e $R/STOP ]; then
  if grep -qE "^(stop rule|time:)" $R/STOP; then echo "$(date '+%F %T') STOP present ($(cat $R/STOP)): not starting" | tee -a $R/LOG.txt; exit 2; fi
  mv $R/STOP $R/STOP.before_$J
fi
for X in $(ls -d $R/xfer/u[0-9][0-9][0-9] 2>/dev/null | sort); do
  N=$((10#$(basename $X | cut -c2-))); U=$(printf "%s/upd_%04d" $R $N)
  [ -e $U/DONE ] && continue
  if (cd $X && sha1sum -c --quiet *.sha1 >/dev/null 2>&1); then
    mkdir -p $U/adapter && cp $X/adapter_config.json $X/adapter_model.safetensors $U/adapter/ && touch $U/DONE \
      && echo "$(date '+%F %T') ingested drc update $N from $X" | tee -a $R/LOG.txt
  fi
done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=$W/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 TMPDIR=$S VLLM_CACHE_ROOT=$S/vllm TRITON_CACHE_DIR=$S/triton
export TORCHINDUCTOR_CACHE_DIR=$S/inductor CUDA_CACHE_PATH=$S/nv VLLM_NO_USAGE_STATS=1 PYTHONPATH=$REPO
NV=/usr/local/cuda-13.0; [ -x $NV/bin/nvcc ] || NV=$W/envs/kshot/lib/python3.12/site-packages/nvidia/cu13
export PATH=$W/envs/kshot/bin:$NV/bin:$PATH CUDA_HOME=$NV FLASHINFER_WORKSPACE_BASE=$W/cache/flashinfer
export VLLM_ALLREDUCE_USE_FLASHINFER=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
unset PYTORCH_CUDA_ALLOC_CONF                 # none in the gen process (vLLM's sleep-mode allocator)
echo "$(date '+%F %T') coloc_run START job $J on $(hostname), $NG GPUs (repo $(cat $REPO/GIT_COMMIT), CUDA_HOME $NV)${CHECK:+ CHECK: $CHECK}" | tee -a $R/LOG.txt
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee -a $R/LOG.txt
CUDA_VISIBLE_DEVICES=$GPUS $PY $SC/kshot3_coloc.py gen --rundir $R --ctl $CTL --model $MODEL --pool $R/pool/pool.jsonl \
  --adapter-in $ADAPTER_IN --tp $NG --hours ${HOURS:-24} $CHECK > $R/logs/coloc_gen_$J.log 2>&1 &
GP=$!
# the trainer's GPU residue while the engine generates must stay small: no NVLink-SHARP buffers for its NCCL
CUDA_VISIBLE_DEVICES=$GPUS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_NVLS_ENABLE=0 $PY -m torch.distributed.run --standalone \
  --nproc_per_node $NG $SC/kshot3_coloc.py train --rundir $R --ctl $CTL --model $MODEL \
  --config $REPO/configs/rl/kshot3_drc.yaml --adapter-in $ADAPTER_IN --kl-ref $R/xfer/static/kshot2_final \
  > $R/logs/coloc_train_$J.log 2>&1 &
TP_=$!
while kill -0 $GP 2>/dev/null; do               # a trainer that dies would leave the gen waiting for DONE: stop it
  if ! kill -0 $TP_ 2>/dev/null; then
    [ -e $CTL/STOP ] || echo "trainer exited ($(grep -E 'Error|error' $R/logs/coloc_train_$J.log | tail -1 | cut -c1-200))" > $CTL/STOP
    sleep 60; kill -TERM $GP 2>/dev/null; break
  fi
  sleep 30
done
wait $GP; echo "gen exit $?"
[ -e $CTL/STOP ] || echo "gen ended without STOP" > $CTL/STOP
wait $TP_; echo "train exit $?"
echo "$(date '+%F %T') coloc_run END: $(cat $CTL/STOP)" | tee -a $R/LOG.txt
