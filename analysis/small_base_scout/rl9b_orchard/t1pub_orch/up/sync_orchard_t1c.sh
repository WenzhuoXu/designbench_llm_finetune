#!/bin/bash
# T1pub collection (Orchard login node): round 3's sync_orchard_r3.sh with run dirs t1c/run, t1c/run_drc and Drive folders
# drc_t1c / orchard_t1c: every 30 min take drc's finished units into run_drc/, mark them done in run/done (new files by temp
# name + rename, so Orchard clients skip them), push Orchard's C/ and done/ to Drive. Stops when run/SYNC_STOP exists.
X=/project/community/wxu2/dopt_b1_9b/lab27/t1c; R=$X/run; Y=$X/run_drc; D=gdrive:dopt_backup/lab27
mkdir -p $R/C $R/done $Y/C $Y/done
while true; do
  rclone copy $D/drc_t1c/C $Y/C --transfers 8 -q
  rclone copy $D/drc_t1c/done $Y/done --transfers 8 -q
  n=0
  for f in $Y/done/*.json; do
    [ -e "$f" ] || continue
    b=$(basename "$f")
    if [ ! -e "$R/done/$b" ]; then cp "$f" "$R/done/.$b.tmp" && mv "$R/done/.$b.tmp" "$R/done/$b" && n=$((n+1)); fi
  done
  rclone copy $R/C $D/orchard_t1c/C --transfers 8 -q
  rclone copy $R/done $D/orchard_t1c/done --transfers 8 -q --exclude '.*'
  echo "$(date '+%F %T') drc C=$(ls $Y/C | wc -l) marked=$n orchard C=$(ls $R/C | wc -l) done=$(ls $R/done | wc -l)"
  [ -f $R/SYNC_STOP ] && break
  sleep 1800
done
