#!/bin/bash
#SBATCH -p preempt
#SBATCH -c 64
#SBATCH --mem=200G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH -J vm_fit4c
#SBATCH -o /project/community/wxu2/dopt_b1_9b/vm_data/logs/fit4c_%j.out
# V_F v4 fits on CPU (coordinator 12-09 17:2x: no general or preempt GPU starts in time): eight instances in parallel,
# 8 threads each; requeue-safe (qsrc/05_fit_v4.sh).
R9=/project/community/wxu2/dopt_b1_9b
export VM_DEVICE=cpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "[vm_fit4c] start $(date) $(hostname) restart ${SLURM_RESTART_COUNT:-0}"
bash $R9/vm_prep/qsrc/05_fit_v4.sh
echo "[vm_fit4c] end $(date)"
