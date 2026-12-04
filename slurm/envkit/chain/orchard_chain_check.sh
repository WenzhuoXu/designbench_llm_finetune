#!/bin/bash
#SBATCH -p general
#SBATCH --qos=general_qos
#SBATCH -A ccm
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=320G
#SBATCH -t 04:00:00
#SBATCH -J dopt_chain_check
#SBATCH -o /home/wxu2/envkit/logs/chain_check_%j.out
# One H100, the dopt_b1 image v3 through pyxis, everything B1 runs, small:
#   0. image check: every package against its pin, flash-attn + causal-conv1d kernels, Qwen3.8-27B in plain vLLM TP1;
#   1. run A through the B1 stage script with the SWITCHOVER.md lines applied (container re-entry included) and
#      the real entry python -m dopt_rl.trainer (configs/b1.yaml) on Qwen3.5-9B (the 27B does not fit one GPU for
#      FSDP training: fp32 master weights alone are ~108 GB), 1 GPU (TP 1, SP 1), 4 prefixes x 4 siblings per update:
#      FSDP load, vLLM in sleep mode, update 1 (rollout, rollout cache, fused-kernel training step, trigger, checkpoint,
#      weight sync with vLLM wake-up), update 2 on the synced weights (checkpoint, sync);
#   2. run B: the stage again with total_training_steps 3: resume from update 2's checkpoint, update 3.
# Inputs: setup_chain.sh + download_model.sh (login node). Submitted by submit.sh (general + a preempt twin).
set -uo pipefail
# the twin still pending in the other partition is cancelled
squeue -h -u $USER -n dopt_chain_check -t PENDING -o %i | grep -v "^${SLURM_JOB_ID}$" | xargs -r scancel
W=/project/community/wxu2
CH=$W/envkit_chain
IMG=$W/images/dopt_b1_20261203_v3.sqsh
J=${SLURM_JOB_ID}
RUN=$CH/run_$J
mkdir -p $RUN/logs $CH/chaindir $CH/cache
T0=$(date +%s)
mark() { echo "$(date '+%F %T') [+$(( $(date +%s) - T0 ))s] $*"; }
mark "node $(hostname) job $J: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} cpus ${SLURM_CPUS_ON_NODE:-?}"
export NVIDIA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all} NVIDIA_DRIVER_CAPABILITIES=compute,utility
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 5 > $RUN/logs/gpu_mem.csv 2>&1 &
SMI=$!

# 0. image check (as orchard_image_check.sh, image already on Orchard)
Q27=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
S0=/tmp/wxu2_imgcheck_$J; mkdir -p $S0
mark "image check: start"
srun --ntasks=1 --cpus-per-task=${SLURM_CPUS_ON_NODE:-1} --container-image=$IMG \
     --container-mounts=$W:$W,/tmp:/tmp,$HOME:$HOME --no-container-remap-root \
     /opt/dopt/bin/dopt-env bash -c "set -o pipefail; export TMPDIR=$S0 VLLM_CACHE_ROOT=$S0/vllm TRITON_CACHE_DIR=$S0/triton \
       TORCHINDUCTOR_CACHE_DIR=$S0/inductor XDG_CACHE_HOME=$S0/xdg FLASHINFER_WORKSPACE_BASE=$S0/fi HF_HUB_OFFLINE=1; \
       echo nproc \$(nproc) ninja \$(command -v ninja) nvcc \$(command -v nvcc); \
       python /opt/dopt/check_image.py --gpu --vllm $Q27" > $RUN/logs/image_check.log 2>&1
mark "image check: rc $? ($(grep -a -E 'CHECK_IMAGE|vLLM load' $RUN/logs/image_check.log | tr '\n' ' '))"
rm -rf $S0

# solver bundle inside the image: shared libraries the bundle's binaries and python cannot find
srun --ntasks=1 --container-image=$IMG --container-mounts=$W:$W --no-container-remap-root \
     /opt/dopt/bin/dopt-env bash -c "B=$W/dopt/solvers; for f in \$B/py/bin/python \$B/bin/ngspice \$B/xfoil/bin/xfoil \$(ls \$B/t1/slic/bin/* 2>/dev/null | head -3); do \
       m=\$(ldd \$f 2>&1 | grep 'not found' | tr '\n' ' '); echo \"\$f: \${m:-all libraries found}\"; done; \
       \$B/py/bin/python -c 'import sys, numpy, scipy; print(sys.version.split()[0], numpy.__version__, scipy.__version__)'" \
     > $RUN/logs/bundle_libs.log 2>&1
mark "bundle in image: $(tr '\n' ' ' < $RUN/logs/bundle_libs.log | cut -c1-600)"

# 1-2. the chain through the stage script (switch-over applied)
MODEL=$(cat $CH/MODEL_PATH 2>/dev/null)
[ -n "$MODEL" ] && [ -s $MODEL/config.json ] || { mark "ABORT: Qwen3.5-9B not downloaded ($CH/MODEL_PATH)"; kill $SMI; exit 1; }
python3 $HOME/envkit/chain/make_stage_copy.py $CH/impl/scripts/b1_stage.sh $RUN/b1_stage_img.sh || { kill $SMI; exit 1; }
export DOPT_B1_IMPL=$CH/impl DOPT_B1_RUN=$RUN DOPT_B1_POOL=$CH/pool_chain QWEN38_27B=$MODEL CHAIN_DIR=$CH/chaindir \
       DOPT_CACHE_ROOT=$CH/cache/$J
COMMON="trainer.n_gpus_per_node=1 actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1 data.train_batch_size=4 \
actor_rollout_ref.actor.ppo_mini_batch_size=2"
stamp() {  # timestamped copy of the trainer log (veRL's console lines carry no time)
  ( tail -n0 -F $RUN/logs/train_gpg.log 2>/dev/null | while IFS= read -r l; do printf '%s %s\n' "$(date '+%T')" "$l"; done ) \
    >> $RUN/logs/train_gpg.ts.log &
  echo $!
}
touch $RUN/logs/train_gpg.log
TS=$(stamp)
mark "run A: updates 1-2 (model $MODEL)"
DOPT_B1_EXTRA="$COMMON trainer.total_training_steps=2" bash $RUN/b1_stage_img.sh > $RUN/logs/stage_A.out 2>&1
mark "run A: rc $?; checkpoints: $(ls $RUN/ckpt_gpg 2>/dev/null | tr '\n' ' ')"
rm -f $RUN/DONE
mark "run B: resume, update 3"
DOPT_B1_EXTRA="$COMMON trainer.total_training_steps=3" bash $RUN/b1_stage_img.sh > $RUN/logs/stage_B.out 2>&1
mark "run B: rc $?; checkpoints: $(ls $RUN/ckpt_gpg 2>/dev/null | tr '\n' ' ')"
sleep 5; pkill -P $TS 2>/dev/null; kill $TS $SMI 2>/dev/null

echo "===== LOG.txt"; cat $RUN/LOG.txt
echo "===== step lines"; grep -a -E '^\S+ step:' $RUN/logs/train_gpg.ts.log | cut -c1-3000
echo "===== resume / checkpoint / sync lines"
grep -a -n -i -E 'Found checkpoint|resum|load(ed|ing) checkpoint|save_checkpoint|rollout cache|B1 trigger|update_weights|wake|sleep|out of memory|Traceback|Error' \
  $RUN/logs/train_gpg.ts.log | grep -v -i -E 'warn.*deprecat' | head -80
echo "===== GPU memory peak (MiB)"; awk -F', ' '{gsub(/ MiB/,"",$2); if ($2+0>m) m=$2+0} END {print m}' $RUN/logs/gpu_mem.csv
echo "===== files"; ls -la $RUN $RUN/ckpt_gpg $RUN/rollout_cache 2>/dev/null; cat $RUN/trigger.json 2>/dev/null
mark "chain check done"
