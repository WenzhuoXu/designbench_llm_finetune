#!/bin/bash
# fin_drc_teacher.sh FAM MD5 : finish the teacher line's final incumbents of family FAM (T3 or T4) on drc CPU, launched as
# fin_drc.sh launches them. Leaders were built on trace with the file of record leaders.py (teacher_leaders.sh) and come
# through gdrive:dopt_backup/xfer_done_c2/leaders/<FAM>_teacher.json; MD5 = first 8 hex of their md5 on trace.
set -uo pipefail
FAM=${1:?T3|T4}; MD=${2:?md5}
D=/storage/wxu/done_c2; C=$D/code; F=$D/fin; mkdir -p $F/leaders $F/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-4}
/usr/bin/rclone copy gdrive:dopt_backup/xfer_done_c2/leaders/${FAM}_teacher.json $F/leaders/ || exit 4
[ "$(md5sum $F/leaders/${FAM}_teacher.json | cut -c1-8)" = $MD ] || { echo "ABORT: leaders md5"; exit 3; }
case $FAM in
  T3) cd /storage/wxu/dopt/fin_t3 && PYTHONPATH=fin_bundle/harness ./env/bin/python $C/fin_c2_t3t4.py T3 $D/data/T3.jsonl \
        $F/leaders/T3_teacher.json $F/T3 teacher > $F/logs/T3_teacher.log 2>&1; echo "T3 teacher rc $?" ;;
  T4) cd /storage/wxu/dopt/t4rev && PYTHONPATH=harness:../fin_t4 ./env/bin/python $C/fin_c2_t3t4.py T4 $D/data/T4.jsonl \
        $F/leaders/T4_teacher.json $F/T4 teacher > $F/logs/T4_teacher.log 2>&1; echo "T4 teacher rc $?" ;;
esac
