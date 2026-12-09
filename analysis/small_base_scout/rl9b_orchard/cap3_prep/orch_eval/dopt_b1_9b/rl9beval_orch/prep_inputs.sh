#!/bin/bash
# 12-09 (coordinator 10:50; owner: eval moves from drc to Orchard). Login node, no compute: bring drc's measurement inputs
# to Orchard and check every file against drc's md5 manifest.
#   $DW mirrors drc's /home/wxu/dopt_9b: repo_meas (the harness of every drc measurement), code_meas, meas (round 1, base 9B,
#   27B, gates, v4.1 problem files), meas_r2, meas_r3, rl9beval/{code,src,seed3} from drc's streamed tar (xfer_orch.sh);
#   rl9beval/meas_cs3_s12 and rl9beval/meas_rl9b_cap20_s3 (runs + EVAL_DONE) from their Drive backups.
set -uo pipefail
E=/project/community/wxu2/dopt_b1_9b/rl9beval_orch; DW=$E/drc; X=gdrive:dopt_backup/drc/home/dopt_9b/xfer_orch_20261209
B=gdrive:dopt_backup/drc/home/dopt_9b/rl9beval
log() { echo "$(date '+%F %T') [prep] $*" | tee -a $E/prep.log; }
mkdir -p $DW $E/xfer
rclone copy $X/manifest $E/xfer/manifest --contimeout 30s --timeout 300s --retries 5 || { log "ABORT: manifest fetch"; exit 2; }
rclone copy $X/meas_inputs.tar $E/xfer/ --contimeout 30s --timeout 900s --retries 5 || { log "ABORT: tar fetch"; exit 2; }
T=$(md5sum < $E/xfer/meas_inputs.tar | cut -d' ' -f1)
[ "$T" = "$(cat $E/xfer/manifest/tar.md5)" ] || { log "ABORT: tar md5 $T != drc's $(cat $E/xfer/manifest/tar.md5)"; exit 2; }
log "tar md5 $T = drc stream"
tar -xf $E/xfer/meas_inputs.tar -C $DW || { log "ABORT: untar"; exit 2; }
(cd $DW && md5sum -c --quiet $E/xfer/manifest/tar.MD5) > $E/xfer/tar_check.log 2>&1 \
  && log "tar: $(wc -l < $E/xfer/manifest/tar.MD5) files md5 = drc originals" || { log "ABORT: tar files differ ($E/xfer/tar_check.log)"; exit 2; }
for d in meas_cs3_s12 meas_rl9b_cap20_s3; do
  mkdir -p $DW/rl9beval/$d
  rclone copy $B/$d/runs $DW/rl9beval/$d/runs --contimeout 30s --timeout 600s --retries 5 --transfers 16 || { log "ABORT: $d runs fetch"; exit 2; }
  rclone copy $B/$d/EVAL_DONE $DW/rl9beval/$d/ --contimeout 30s --timeout 120s --retries 5 || touch $DW/rl9beval/$d/EVAL_DONE.missing
done
(cd $DW && md5sum -c --quiet $E/xfer/manifest/drive.MD5) > $E/xfer/drive_check.log 2>&1 \
  && log "Drive copies: $(wc -l < $E/xfer/manifest/drive.MD5) files of meas_cs3_s12 + meas_rl9b_cap20_s3 md5 = drc originals" \
  || { log "ABORT: Drive copies differ from drc ($E/xfer/drive_check.log)"; exit 2; }
O=/project/community/wxu2/dopt/data/families/v4/T2/heldout.jsonl
[ "$(md5sum < $O | cut -d' ' -f1)" = "$(cut -d' ' -f1 $E/xfer/manifest/T2.MD5)" ] && log "T2 heldout on Orchard md5 = drc's" || { log "ABORT: T2 heldout differs"; exit 2; }
rm -f $E/xfer/meas_inputs.tar
touch $E/PREP_DONE; log DONE
