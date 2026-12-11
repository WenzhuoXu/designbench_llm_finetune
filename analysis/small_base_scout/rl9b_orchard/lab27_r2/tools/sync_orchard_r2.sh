#!/bin/bash
# lab27 ROUND 2: sync_orchard.sh with run dirs run2 / run2_drc and Drive folders drc_run2 / orchard_run2.
# lab27 (Orchard login node): every 30 min take drc's finished units from Drive into run_drc/, mark them done in run/done
# (new files by temp name + rename, so Orchard clients skip them), and push Orchard's C/ and done/ to Drive.
# Stops when run/SYNC_STOP exists (after one last pass).
L=/project/community/wxu2/dopt_b1_9b/lab27; R=$L/run2; X=$L/run2_drc; D=gdrive:dopt_backup/lab27
mkdir -p $R/C $R/done $X/C $X/done
while true; do
  rclone copy $D/drc_run2/C $X/C --transfers 8 -q
  rclone copy $D/drc_run2/done $X/done --transfers 8 -q
  n=0
  for f in $X/done/*.json; do
    [ -e "$f" ] || continue
    b=$(basename "$f")
    if [ ! -e "$R/done/$b" ]; then cp "$f" "$R/done/.$b.tmp" && mv "$R/done/.$b.tmp" "$R/done/$b" && n=$((n+1)); fi
  done
  rclone copy $R/C $D/orchard_run2/C --transfers 8 -q
  rclone copy $R/done $D/orchard_run2/done --transfers 8 -q --exclude '.*'
  echo "$(date '+%F %T') drc C=$(ls $X/C | wc -l) marked=$n orchard C=$(ls $R/C | wc -l) done=$(ls $R/done | wc -l)"
  [ -f $R/SYNC_STOP ] && break
  sleep 1800
done
