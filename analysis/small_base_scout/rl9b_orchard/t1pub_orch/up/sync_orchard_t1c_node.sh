#!/bin/bash
# T1pub collection, Orchard side of the Drive sync, on the chain job's compute node (coordinator 12-13 11:3x: nothing
# long-lived on the login node). Started in the background by stage 84 (84_lab27t1c_9b.sh) with the stage's pid; a stage
# rerun in this job or in the successor job starts it again. Every 30 min: pull drc's results and done markers
# (gdrive:dopt_backup/lab27/drc_t1c) into lab27/t1c/run_drc and mark drc's done units in run/done (new files, temp + mv);
# push run/C and run/done to gdrive:dopt_backup/lab27/orchard_t1c. When the stage's process is gone: one last pass, exit.
X=/project/community/wxu2/dopt_b1_9b/lab27/t1c; R=$X/run; Y=$X/run_drc; D=gdrive:dopt_backup/lab27; P=$1
RC=/usr/bin/rclone
mkdir -p $R/C $R/done $Y/C $Y/done
pass() {
  $RC copy $D/drc_t1c/C $Y/C --transfers 8 -q
  $RC copy $D/drc_t1c/done $Y/done --transfers 8 -q
  n=0
  for f in $Y/done/*.json; do
    [ -e "$f" ] || continue
    b=$(basename "$f")
    if [ ! -e "$R/done/$b" ]; then cp "$f" "$R/done/.$b.tmp" && mv "$R/done/.$b.tmp" "$R/done/$b" && n=$((n+1)); fi
  done
  $RC copy $R/C $D/orchard_t1c/C --transfers 8 -q
  $RC copy $R/done $D/orchard_t1c/done --transfers 8 -q --exclude '.*'
  echo "$(date '+%F %T') $(hostname -s) drc C=$(ls $Y/C | wc -l) marked=$n orchard C=$(ls $R/C | wc -l) done=$(ls $R/done | wc -l)"
}
echo "$(date '+%F %T') $(hostname -s) sync start (stage pid $P, job ${SLURM_JOB_ID:-?})"
while :; do
  pass
  for i in $(seq 1 30); do
    kill -0 $P 2>/dev/null || { pass; echo "$(date '+%F %T') stage pid $P gone: last pass done, exit"; exit 0; }
    sleep 60
  done
done
