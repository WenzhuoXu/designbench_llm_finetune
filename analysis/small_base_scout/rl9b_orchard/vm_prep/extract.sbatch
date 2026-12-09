#!/bin/bash
#SBATCH -p preempt
#SBATCH -c 64
#SBATCH --mem=220G
#SBATCH -t 03:00:00
#SBATCH --requeue
#SBATCH -J vm_extract
#SBATCH -o /project/community/wxu2/dopt_b1_9b/vm_data/logs/extract_%j.out
# Value model V_F, step 1: states and target rows from existing data (CPU only; dopt_vm/extract.py).
R9=/project/community/wxu2/dopt_b1_9b
source /project/community/wxu2/dopt/solvers/env.sh
export PYTHONPATH=$R9/harness:$R9/impl_cap4:$R9/vm_prep PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=$R9/vm_data/ext_v1
echo "[vm_extract] start $(date) $(hostname) python $DOPT_PYTHON"
rm -rf $OUT.tmp && mkdir -p $OUT.tmp
$DOPT_PYTHON -m dopt_vm.extract --out $OUT.tmp --workers 60 || { echo "[vm_extract] FAILED rc=$?"; exit 1; }
rm -rf $OUT && mv $OUT.tmp $OUT && touch $OUT/DONE
echo "[vm_extract] done $(date)"
