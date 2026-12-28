#!/bin/bash
# fin_drc_ext.sh TAG [FAM...] : T3/T4 finishes of criterion 2 for a stored line copied to $D/meas_<TAG>/episodes_<FAM>/
# (fcr1g17, cs3), exactly as fin_drc.sh runs them for the base lines: leaders by the file of record t4rev/finn/leaders.py,
# finisher fin_c2_t3t4.py in the adopted environments, then score_c2.py into tables/<FAM>_<TAG>.json.
set -uo pipefail
TAG=${1:?tag}; shift; FAMS=${*:-T3 T4}
D=/storage/wxu/done_c2; C=$D/code; F=$D/fin; mkdir -p $F/leaders $F/logs $D/tables
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-4}
for FAM in $FAMS; do
  ED=$D/meas_$TAG/episodes_$FAM
  [ "$(ls $ED/*.jsonl 2>/dev/null | wc -l)" -eq 30 ] || { echo "ABORT: $ED does not hold 30 episodes"; exit 3; }
  python3 /storage/wxu/dopt/t4rev/finn/leaders.py $FAM $ED $F/leaders/${FAM}_$TAG.json || exit 4
  case $FAM in
    T3) ( cd /storage/wxu/dopt/fin_t3 && PYTHONPATH=fin_bundle/harness ./env/bin/python $C/fin_c2_t3t4.py T3 $D/data/T3.jsonl \
          $F/leaders/T3_$TAG.json $F/T3 $TAG > $F/logs/T3_$TAG.log 2>&1 ); echo "T3 $TAG rc $?" ;;
    T4) ( cd /storage/wxu/dopt/t4rev && PYTHONPATH=harness:../fin_t4 ./env/bin/python $C/fin_c2_t3t4.py T4 $D/data/T4.jsonl \
          $F/leaders/T4_$TAG.json $F/T4 $TAG > $F/logs/T4_$TAG.log 2>&1 ); echo "T4 $TAG rc $?" ;;
  esac
  ( cd $D && PYTHONPATH=/storage/wxu/dopt/repo/harness python3 $C/score_c2.py $FAM data/$FAM.jsonl fin/leaders/${FAM}_$TAG.json fin/$FAM $TAG tables/${FAM}_$TAG.json \
      > tables/${FAM}_$TAG.score.out 2>&1 ); echo "score $FAM $TAG rc $?"
done
echo "ALL DONE $TAG"
