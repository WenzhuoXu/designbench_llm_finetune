#!/bin/bash
# 9B line (2026-12-05 evening): installs the current 9B overlay files into an EXISTING 9B impl (deploy_9b.sh leaves an
# existing impl as it is). Each file goes in by temp name + mv; MD5SUMS is rewritten. Nothing runs.
#   bash update_overlay_9b.sh orchard <src dir>   -> /project/community/wxu2/dopt_b1_9b/impl
#   bash update_overlay_9b.sh trace   <src dir>   -> /trace/scratch/biosimmlab/wxu2/dopt/code/b1_9b/impl
# <src dir>/overlay holds the files below (branch claude/upbeat-bassi-bb4a89, analysis/small_base_scout/rl9b_orchard).
# Never touches the 27B's /project/community/wxu2/dopt_b1 or the 9B scripts/ dir (Orchard job 181645 runs from it).
set -uo pipefail
WHERE=$1; SRC=$(cd "$2" && pwd)
case $WHERE in
  orchard) D=/project/community/wxu2/dopt_b1_9b ;;
  trace)   D=/trace/scratch/biosimmlab/wxu2/dopt/code/b1_9b ;;
  *) echo "usage: update_overlay_9b.sh orchard|trace <src dir>"; exit 2 ;;
esac
I=$D/impl
[ -d $I/dopt_rl ] || { echo "ABORT: $I is not an installed 9B impl"; exit 3; }
case "$(realpath -m $I)/" in /project/community/wxu2/dopt_b1/*) echo "ABORT: $I is the 27B impl"; exit 3 ;; esac
log() { echo "$(date '+%F %T') [update_overlay_9b $WHERE] $*" | tee -a $D/DEPLOY.log; }
FILES="dopt_rl/agent_loop.py dopt_rl/losses.py dopt_rl/trainer.py configs/b1_9b.yaml configs/agent_loops_9b.yaml
configs/adv_scale_seed_27b.json scripts/b1_stage_9b.sh scripts/ckpt_backup_loop.sh"
for f in $FILES; do
  [ -s $SRC/overlay/$f ] || { log "ABORT: $SRC/overlay/$f missing"; exit 4; }
done
for f in $FILES; do
  d=$(dirname $I/$f); b=$(basename $f)
  tr -d '\r' < $SRC/overlay/$f > $d/.$b.tmp
  case $b in *.sh) chmod +x $d/.$b.tmp ;; esac
  mv $d/.$b.tmp $I/$f
  log "$f $(md5sum < $I/$f | cut -c1-8)"
done
(cd $I && find . -type f ! -name MD5SUMS ! -path '*/__pycache__/*' | sort | xargs md5sum > MD5SUMS)
log "overlay updated in $I (MD5SUMS rewritten)"
