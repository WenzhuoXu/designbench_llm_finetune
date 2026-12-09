#!/bin/bash
#SBATCH -p preempt
#SBATCH -c 16
#SBATCH --mem=100G
#SBATCH -t 00:30:00
#SBATCH -J vm_fit4_cpu
#SBATCH -o /project/community/wxu2/dopt_b1_9b/vm_data/logs/fit4_cpu_%j.out
# Code check of dopt_vm/fit4.py on CPU with a few steps per stage (no result is read from it), so a code fault cannot
# waste the general H100 slot.
R9=/project/community/wxu2/dopt_b1_9b
export PYTHONPATH=$R9/vm_prep PYTHONNOUSERSITE=1 VM_DEVICE=cpu OMP_NUM_THREADS=16
PY=/project/community/wxu2/envs/verl/bin/python
O=$R9/vm_data/fit_v4_cpucheck
rm -rf $O && mkdir -p $O
for F in T2 T3; do for P in repair improve; do
  $PY -m dopt_vm.fit4 --data $R9/vm_data/ext_v4 --out $O --family $F --phase $P --min1 3 --max1 3 --min2 2 --max2 2 || echo "[cpu_check] $F $P FAILED"
done; done
$PY -m dopt_vm.fit4 --out $O --report | head -30
echo "[cpu_check] end $(date)"
