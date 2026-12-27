#!/bin/bash
# Fetch merged 9B checkpoints from Drive (copies of Orchard dopt_b1_9b/<NAME>), md5-checked against the Orchard list.
set -uo pipefail
D=/storage/wxu/done_c2
for NAME in "$@"; do
  MD=$D/models/$NAME; mkdir -p $MD
  [ -f $MD/.md5ok ] && continue
  until /usr/bin/rclone lsf gdrive:dopt_backup/xfer_done_c2/ 2>/dev/null | grep -qx "$NAME.DONE"; do sleep 120; done
  /usr/bin/rclone copy gdrive:dopt_backup/xfer_done_c2/$NAME $MD --transfers 4 || { echo "$(date '+%F %T') $NAME fetch failed"; continue; }
  /usr/bin/rclone copyto gdrive:dopt_backup/xfer_done_c2/$NAME.DONE $MD/.orchard.md5
  if (cd $MD && md5sum -c --quiet .orchard.md5); then touch $MD/.md5ok; echo "$(date '+%F %T') $NAME ok ($(du -sh $MD | cut -f1))"
  else echo "$(date '+%F %T') $NAME MD5 MISMATCH"; fi
done
