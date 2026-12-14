#!/bin/bash
# Recovery 12-14, part 2 (node, file work): what stage 95 and the T1pub side of the RL stages read beyond stage 93r:
#   lab27/t1c/stack + data/train.jsonl (setup_t1c_orch.sh with drc's t1pub_stack.tgz 5ccd3b08 and the 09:42 train file
#   09e6aa46, both pulled from gdrive:dopt_backup/recovery_20261214/t1c_up), pool2 and the state lists (t1c_xfer, MANIFEST
#   checked; t1c_install_orch.sh's copies without its stage install), cache/home_r3b (install_r3b.sh's seeding), cache/vllm.
set -uo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; X=$L/t1c; HS=$HOME/dopt_stack; U=$X/up
log() { echo "=== $(date '+%F %T') [restore2 t1c] $*" | tee -a $HS/RECOVERY_LOG.txt; }
[ -e $X/harness_t1c/COMMIT ] || { log "ABORT: harness_t1c not built yet"; exit 3; }
[ -e $W/dopt/solvers/.unpacked ] || { log "ABORT: solvers not unpacked yet"; exit 3; }
mkdir -p $U && cp -rn $HS/src/t1pub_orch_up/. $U/
/usr/bin/rclone copy gdrive:dopt_backup/recovery_20261214/t1c_up $U -q || { log "ABORT: pull t1c_up"; exit 4; }
if [ ! -e $X/stack ]; then
  bash $U/setup_t1c_orch.sh > $HS/setup_t1c_orch.out 2>&1 || { log "ABORT: setup_t1c_orch.sh ($(tail -2 $HS/setup_t1c_orch.out | tr '\n' ' ' | cut -c1-300))"; exit 4; }
fi
log "t1c stack: $(find $X/stack -type f | wc -l) files; $($X/stack/ngspice_trace/ngspice.sh -v 2>&1 | grep -m1 ngspice); setup md5 list: $(tail -12 $HS/setup_t1c_orch.out | awk '{print substr($1,1,8), $2}' | tr '\n' ' ')"
(cd $X/xfer_drive && md5sum -c --quiet MANIFEST.md5) || { log "ABORT: t1c_xfer MANIFEST.md5"; exit 4; }
[ -e $X/pool2 ] || cp -a $X/xfer_drive/pool2 $X/pool2
for f in states_t1pub_v3.jsonl states_orch.jsonl; do [ -e $X/$f ] || cp $X/xfer_drive/$f $X/$f; done
log "pool2 ($(wc -l < $X/pool2/pool.jsonl) prefixes, md5 $(md5sum < $X/pool2/pool.jsonl | cut -c1-8)) and state lists in place (t1c_xfer MANIFEST ok)"
CH=$W/cache/home_r3b
if [ ! -e $CH/.seeded ]; then
  mkdir -p $CH/.cache $CH/.nv $CH/.config
  cp -r --preserve=timestamps $HOME/.triton $CH/; cp -r --preserve=timestamps $HOME/.nv/ComputeCache $CH/.nv/
  cp -r --preserve=timestamps $HOME/.cache/flashinfer $CH/.cache/ 2>/dev/null
  touch $CH/.seeded; log "seeded $CH ($(du -sh $CH | cut -f1))"
fi
mkdir -p $W/cache/vllm $W/cache/xdg
log "done"
