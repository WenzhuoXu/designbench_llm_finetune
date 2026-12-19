#!/bin/bash
# T3 / T4 finishes of criterion 2 on drc CPU, where the adopted T3 and T4 finishers were built and run (j3469, j3570).
# usage: fin_drc.sh design0            finisher alone from each problem's design0 (T3, T4)
#        fin_drc.sh episodes 9b|27b    finisher on the final incumbent of every stored base-line episode (T3, T4)
# Launch as each was launched: T3 cwd fin_t3, PYTHONPATH=fin_bundle/harness; T4 cwd t4rev, PYTHONPATH=harness:../fin_t4.
set -uo pipefail
KIND=${1:?design0 or episodes}; LINE=${2:-}
D=/storage/wxu/done_c2; C=$D/code; F=$D/fin; mkdir -p $F/leaders $F/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-4}
if [ $KIND = design0 ]; then
  TAG=d0
  for FAM in T3 T4; do python3 $C/mk_leaders_c2.py $FAM $D/data/$FAM.jsonl $F/leaders/${FAM}_d0.json; done
else
  TAG=$LINE
  case $LINE in 9b) METHOD=base_qwen35_9b ;; 27b) METHOD=base_qwen38 ;; *) echo "line 9b|27b"; exit 2 ;; esac
  for FAM in T3 T4; do
    ED=$D/meas_$LINE/runs/episodes_$FAM/$METHOD
    [ "$(ls $ED/*.jsonl 2>/dev/null | wc -l)" -eq 30 ] || { echo "ABORT: $ED does not hold 30 episodes"; exit 3; }
    python3 /storage/wxu/dopt/t4rev/finn/leaders.py $FAM $ED $F/leaders/${FAM}_$LINE.json
  done
fi
cd /storage/wxu/dopt/fin_t3 && PYTHONPATH=fin_bundle/harness ./env/bin/python $C/fin_c2_t3t4.py T3 $D/data/T3.jsonl \
  $F/leaders/T3_$TAG.json $F/T3 $TAG > $F/logs/T3_$TAG.log 2>&1; echo "T3 $TAG rc $?"
cd /storage/wxu/dopt/t4rev && PYTHONPATH=harness:../fin_t4 ./env/bin/python $C/fin_c2_t3t4.py T4 $D/data/T4.jsonl \
  $F/leaders/T4_$TAG.json $F/T4 $TAG > $F/logs/T4_$TAG.log 2>&1; echo "T4 $TAG rc $?"
