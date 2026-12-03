#!/bin/bash
# Orchard login-node helper for the base-arm stage (compute nodes may lack a Drive route):
#  - copies each relayed v4 family the stage owns (T3, T1) from Drive into $IN/<FAM> (+ COPIED marker)
#  - backs up the stage outputs to Drive (gbk keep) after a family is done
# Runs up to HOURS (default 10) and ends when every family is backed up or marked bad.
set -uo pipefail
W=/project/community/wxu2
IN=$W/dopt/data/families/v4
OUT=$W/dopt/runs/v4_heldout_base
FAMS=${FAMS:-"T3 T1"}
DREL=trace/scratch/dopt/data/families/v4
ORCH_REL=orchard/project/dopt/runs/v4_heldout_base
RC=${RCLONE:-rclone}
END=$(( $(date +%s) + ${HOURS:-10} * 3600 ))
mkdir -p $IN $OUT/state
while [ $(date +%s) -lt $END ]; do
  left=0
  for F in $FAMS; do
    [ -f $OUT/state/$F.bad ] && continue
    if [ ! -f $IN/$F/COPIED ]; then
      left=1
      if [ -n "$($RC lsf gdrive:dopt_backup/$DREL/$F/RELAYED 2>/dev/null)" ]; then
        $RC copy gdrive:dopt_backup/$DREL/$F $IN/$F -l && touch $IN/$F/COPIED && echo "$(date '+%F %T') $F copied"
      fi
    elif [ -f $OUT/state/$F.done ] && [ ! -f $OUT/state/$F.backed ]; then
      left=1
      ~/bin/gbk.sh $OUT $ORCH_REL keep && touch $OUT/state/$F.backed && echo "$(date '+%F %T') $F backed up"
    elif [ ! -f $OUT/state/$F.backed ]; then
      left=1
    fi
  done
  [ $left -eq 0 ] && { echo "$(date '+%F %T') all families copied and backed up"; break; }
  sleep 120
done
