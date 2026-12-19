#!/bin/bash
# teacher_leaders.sh FAM... : leaders of the teacher line's stored episodes (done_c3/teacher/episodes/teacher_dsv41f),
# built per family with the file of record t4rev/finn/leaders.py (copied unchanged as code/leaders_t4rev.py) into
# leaders/<FAM>_teacher.json; T3/T4 leaders are also copied to gdrive:dopt_backup/xfer_done_c2/leaders/ for drc.
set -uo pipefail
D=/trace/scratch/biosimmlab/wxu2/dopt
W=$D/done_c2; cd $W
PY=$D/envs/harness/bin/python
E=$D/done_c3/teacher/episodes/teacher_dsv41f
for FAM in "$@"; do
  ED=$W/teacher_eps/$FAM; mkdir -p $ED; rm -f $ED/*.jsonl
  for f in $E/${FAM}_*.jsonl; do ln -s $f $ED/; done
  $PY code/leaders_t4rev.py $FAM $ED leaders/${FAM}_teacher.json
  case $FAM in T3|T4) ~/bin/rclone copy leaders/${FAM}_teacher.json gdrive:dopt_backup/xfer_done_c2/leaders/ && \
                      echo "$FAM drive md5 $(md5sum leaders/${FAM}_teacher.json | cut -c1-8)";; esac
done
