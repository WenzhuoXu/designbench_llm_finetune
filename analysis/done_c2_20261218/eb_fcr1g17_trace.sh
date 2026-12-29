#!/bin/bash
# Criterion 3, head fcr1g17 on EngiBench (coordinator 12-29 00:50), on trace: the stored EngiBench setup of the cs3 and
# base 9B episodes (run_eb_trace.sh) cannot run as is on drc (HeatConduction2D's dolfin-adjoint simulator is the apptainer
# image dopt_bench/images/pyadjoint_master.sif on trace; drc has no apptainer and no EngiBench client environment).
# 1. the bf16 merged copy served for the drc seed blocks comes from Drive (gbk.sh upload from drc, md5-checked there) and
#    is checked again here file by file (rclone check against Drive);
# 2. run_eb_trace.sh fcr1g17 (same harness, problems, sampling, budgets and server settings as the cs3 / base arms).
set -uo pipefail
W=/trace/scratch/biosimmlab/wxu2/dopt/done_c3; M=$W/merged_fcr1g17; R=$HOME/bin/rclone
SRC=gdrive:dopt_backup/drc/storage/done_c2/models/merged_fcr1g17
F=(--contimeout 20s --timeout 300s --retries 5 --low-level-retries 20 --transfers 8 --checkers 16)
if [ ! -f $M/.trace_ok ]; then
  mkdir -p $M
  $R copy $SRC $M "${F[@]}" || { echo "ABORT: rclone copy"; exit 3; }
  $R check $SRC $M "${F[@]}" || { echo "ABORT: rclone check"; exit 3; }
  [ "$(ls $M/model.safetensors-0000*-of-00004.safetensors | wc -l)" -eq 4 ] && [ -s $M/MERGE.json ] || { echo "ABORT: files"; exit 3; }
  date '+%F %T md5 = Drive' > $M/.trace_ok
fi
echo "merged copy: $(du -sh $M | cut -f1), adapter_sha1 $(python3 -c "import json; print(json.load(open('$M/MERGE.json'))['adapter_sha1'][:12])")"
exec bash $W/code/run_eb_trace.sh fcr1g17
