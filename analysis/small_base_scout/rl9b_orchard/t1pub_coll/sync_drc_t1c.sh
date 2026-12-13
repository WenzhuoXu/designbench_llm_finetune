#!/bin/bash
# T1pub collection (drc): every 30 min push drc's finished units (run/C, run/done) to Drive and take Orchard's done markers
# (round 3's sync_drc_r3.sh with Drive folders drc_t1c / orchard_t1c). Stops when run/SYNC_STOP exists (after one last push).
R=/home/wxu/dopt_9b/t1pub/coll/run; D=gdrive:dopt_backup/lab27
mkdir -p $R/C $R/done
while true; do
  rclone copy $R/C $D/drc_t1c/C --transfers 8 -q
  rclone copy $R/done $D/drc_t1c/done --transfers 8 -q
  rclone copy $D/orchard_t1c/done $R/done --ignore-existing --transfers 8 -q 2>/dev/null
  echo "$(date '+%F %T') pushed C=$(ls $R/C | wc -l) done=$(ls $R/done | wc -l)"
  [ -f $R/SYNC_STOP ] && break
  sleep 1800
done
