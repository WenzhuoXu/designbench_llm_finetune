#!/bin/bash
# T1pub collection driver on drc (coordinator 12-13 09:2x): the step-4 siblings (cs3 role) run first; the 27B units start
# once coll/GO_G27 exists (written when the train file carries `ordinary`): a running cs3 run is stopped (TERM; every
# decision is checkpointed and resumes), the g27 run goes to its end, then the cs3 run resumes to its end. STOP: run/STOP.
set -uo pipefail
C=/home/wxu/dopt_9b/t1pub/coll
log() { echo "=== $(date '+%F %T') [t1c chain] $*" | tee -a $C/LOG.txt; }
n=$(wc -l < $C/states_t1pub.jsonl); NEED_cs3=$((3 * n)); NEED_g27=$((2 * n))
done_n() { ls $C/run/C 2>/dev/null | grep -c "__$1_[0-9]*\.jsonl$"; }
log "start: $n states; g27 $(done_n g27)/$NEED_g27, cs3 $(done_n cs3)/$NEED_cs3 done"
if [ $(done_n cs3) -lt $NEED_cs3 ] && [ ! -e $C/GO_G27 ]; then
  ROLE=cs3 setsid bash $C/t1c_drc.sh & RP=$!
  while kill -0 $RP 2>/dev/null; do
    [ -e $C/GO_G27 ] && { log "GO_G27: stopping the cs3 run (cs3 $(done_n cs3)/$NEED_cs3 done; the rest resume after g27)"; kill -TERM -- -$RP; wait $RP; break; }
    sleep 30
  done
fi
until [ -e $C/GO_G27 ]; do [ -e $C/run/STOP ] && { log "STOP"; exit 0; }; sleep 60; done
[ $(done_n g27) -lt $NEED_g27 ] && { log "g27 run: $(cat $C/GO_G27 | head -1)"; ROLE=g27 bash $C/t1c_drc.sh; }
[ -e $C/run/STOP ] && { log "STOP"; exit 0; }
[ $(done_n cs3) -lt $NEED_cs3 ] && ROLE=cs3 bash $C/t1c_drc.sh
log "end: g27 $(done_n g27)/$NEED_g27, cs3 $(done_n cs3)/$NEED_cs3 done"
