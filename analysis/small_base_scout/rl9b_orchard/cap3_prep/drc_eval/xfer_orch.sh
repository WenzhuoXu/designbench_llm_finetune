#!/bin/bash
# 12-09 (coordinator 10:50, owner: move the held-out eval to Orchard, free drc): stream the measurement inputs to Drive for
# Orchard. Nothing is written on drc except the file list, the md5 manifest and the log (drc disk is kept free).
#   tar (streamed, rclone rcat): repo_meas (harness used by every drc measurement), code_meas, rl9beval/{code,src,seed3,*.sh},
#     meas/{data,runs/sft,runs/base,ref} (round 1 + base 9B + 27B + gates), meas_r2/runs/sft, meas_r3/runs/sft
#   md5 manifest of the tar's files AND of meas_cs3_s12 / meas_rl9b_cap20_s3 (runs + EVAL_DONE), which Orchard copies from their
#   Drive backups and checks against this manifest.
set -uo pipefail
W=/home/wxu/dopt_9b; E=$W/rl9beval; X=$E/xfer_orch; DST=gdrive:dopt_backup/drc/home/dopt_9b/xfer_orch_20261209
mkdir -p $X
cd $W
{ find repo_meas code_meas rl9beval/code rl9beval/src meas/data meas/runs/sft meas/runs/base meas/ref meas_r2/runs/sft meas_r3/runs/sft -type f ! -path '*/__pycache__/*'
  ls rl9beval/seed3/*.py rl9beval/seed3/*.sh rl9beval/*.sh rl9beval/expected/merged_run3.SHA1SUMS; } | sort > $X/tar.list
{ find rl9beval/meas_cs3_s12/runs rl9beval/meas_rl9b_cap20_s3/runs -type f; ls rl9beval/meas_cs3_s12/EVAL_DONE rl9beval/meas_rl9b_cap20_s3/EVAL_DONE; } | sort > $X/drive.list
xargs -d '\n' md5sum < $X/tar.list > $X/tar.MD5
xargs -d '\n' md5sum < $X/drive.list > $X/drive.MD5
md5sum /storage/wxu/dopt/data/families/v4/T2/heldout.jsonl > $X/T2.MD5
echo "tar files $(wc -l < $X/tar.list), $(xargs -d '\n' du -cb < $X/tar.list | tail -1 | cut -f1) bytes; drive files $(wc -l < $X/drive.list)"
tar -cf - -T $X/tar.list | tee >(md5sum | cut -d' ' -f1 > $X/tar.md5) | rclone rcat $DST/meas_inputs.tar --contimeout 30s --timeout 600s
echo "rcat rc=$?"; sleep 5
rclone copy $X $DST/manifest --contimeout 30s --timeout 120s && echo "manifest copied"
echo "tar md5 $(cat $X/tar.md5); drive md5 $(rclone md5sum $DST/meas_inputs.tar | cut -d' ' -f1)"
echo DONE
