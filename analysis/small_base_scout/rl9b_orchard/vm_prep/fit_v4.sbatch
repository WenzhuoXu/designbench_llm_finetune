#!/bin/bash
#SBATCH -p general
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 06:00:00
#SBATCH -J vm_fit4
#SBATCH -o /project/community/wxu2/dopt_b1_9b/vm_data/logs/fit4_%j.out
# V_F v4 fits on the general H100: runs qsrc/05_fit_v4.sh once and exits (the GPU is released when the fits are done).
R9=/project/community/wxu2/dopt_b1_9b
echo "[vm_fit4] start $(date) $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L
bash $R9/vm_prep/qsrc/05_fit_v4.sh
echo "[vm_fit4] end $(date)"
