#!/bin/bash
# lab27 ROUND 3 (drc): sync_drc.sh with run dir run3 and Drive folders drc_run3 / orchard_run3.
# lab27: every 30 min push drc's finished units (C/, done/) to Drive and take Orchard's done markers, so neither site
# repeats a unit the other has finished. Stops when run/SYNC_STOP exists (after one last push).
R=/storage/wxu/lab27/run3; D=gdrive:dopt_backup/lab27
mkdir -p $R/C $R/done
while true; do
  rclone copy $R/C $D/drc_run3/C --transfers 8 -q
  rclone copy $R/done $D/drc_run3/done --transfers 8 -q
  rclone copy $D/orchard_run3/done $R/done --ignore-existing --transfers 8 -q 2>/dev/null
  echo "$(date '+%F %T') pushed C=$(ls $R/C | wc -l) done=$(ls $R/done | wc -l)"
  [ -f $R/SYNC_STOP ] && break
  sleep 1800
done
