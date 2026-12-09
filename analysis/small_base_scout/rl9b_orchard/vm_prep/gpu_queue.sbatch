#!/bin/bash
#SBATCH -p general
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 12:00:00
#SBATCH -J vm_fit
#SBATCH -o /project/community/wxu2/dopt_b1_9b/vm_data/logs/gpu_%j.out
# Value model V_F on the Orchard general H100 (owner 12-09: "你使用orchard上的单卡训吧"). The job holds the GPU and runs
# the fit scripts placed in vm_prep/queue (in name order; each is moved to queue_done when it has run), so the fit,
# its refits and the fallback architecture run on the same GPU without a new place in line. STOP ends the job.
R9=/project/community/wxu2/dopt_b1_9b
Q=$R9/vm_prep/queue
mkdir -p $Q $R9/vm_prep/queue_done
echo "[vm_gpu] start $(date) $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L
while [ ! -f $R9/vm_prep/STOP ]; do
  s=$(ls $Q/*.sh 2>/dev/null | sort | head -1)
  if [ -n "$s" ]; then
    b=$(basename $s)
    mv $s $R9/vm_prep/queue_done/$b
    echo "[vm_gpu] $(date) run $b"
    bash $R9/vm_prep/queue_done/$b > $R9/vm_data/logs/q_${SLURM_JOB_ID}_$b.log 2>&1
    echo "[vm_gpu] $(date) $b rc=$?"
  else
    sleep 20
  fi
done
echo "[vm_gpu] STOP $(date)"
