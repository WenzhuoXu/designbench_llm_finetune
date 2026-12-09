#!/bin/bash
#SBATCH -p preempt
#SBATCH -c 64
#SBATCH --mem=220G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -J vm_extract
#SBATCH -o /project/community/wxu2/dopt_b1_9b/vm_data/logs/extract_%j.out
# Value model V_F v4, step 1: per-problem design archive, states and target rows from existing data (CPU only; dopt_vm/extract.py).
R9=/project/community/wxu2/dopt_b1_9b
source /project/community/wxu2/dopt/solvers/env.sh
export PYTHONPATH=$R9/harness:$R9/impl_cap4:$R9/vm_prep PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=$R9/vm_data/ext_v4
echo "[vm_extract] start $(date) $(hostname) python $DOPT_PYTHON"
rm -rf $OUT.tmp $OUT.smoke && mkdir -p $OUT.tmp $OUT.smoke
# a few hundred logs first, so a code fault ends the job in minutes
$DOPT_PYTHON -m dopt_vm.extract --out $OUT.smoke --workers 60 --limit 400 || { echo "[vm_extract] smoke FAILED rc=$?"; exit 1; }
$DOPT_PYTHON -c "import json,sys; r=json.load(open('$OUT.smoke/extract_report.json')); print('[vm_extract] smoke', r['logs'], 'logs', r['errors'], 'errors', r['error_examples'][:3]); sys.exit(1 if r['errors'] > 0.02 * r['logs'] else 0)" || { echo "[vm_extract] smoke errors"; exit 1; }
$DOPT_PYTHON -m dopt_vm.extract --out $OUT.tmp --workers 60 || { echo "[vm_extract] FAILED rc=$?"; exit 1; }
rm -rf $OUT && mv $OUT.tmp $OUT && touch $OUT/DONE
echo "[vm_extract] done $(date)"
