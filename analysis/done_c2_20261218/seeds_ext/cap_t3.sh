#!/bin/bash
# T3 on drc ends at seed 11 (coordinator 12-28 23:55; Orchard measures T3 seeds 12-20). seeds_ext_alt.sh (running, not
# changed) would go on to T3 block 12-14; this watcher stops it by TERM when that block begins (its trap stops the cs3
# server while it loads; no episode started) and restarts seeds_ext_alt.sh with ORDER=T2pub, so only T2pub blocks follow,
# each while T2pub's own k > seeds done. If T2pub is closed by then, that run logs "closed" and END at once (GPU 4 free).
# usage: DPID=<seeds_ext_alt.sh pid> nohup bash cap_t3.sh > logs/cap_t3.out 2>&1 &
set -u
X=/storage/wxu/done_c2/seeds_ext; LOG=$X/RUN_LOG_T3T2.txt; DPID=${DPID:?driver pid}
hlog() { echo "$(date '+%F %T') [cap_t3] $*" >> $LOG; echo "$(date '+%F %T') $*"; }
SENT=0
hlog "watching seeds_ext_alt.sh pid $DPID: T3 ends at seed 11 on drc (order 12-28 23:55)"
while kill -0 $DPID 2>/dev/null; do
  if grep -q '\[alt T3\] block seeds 12-14 start' $LOG; then
    hlog "T3 block seeds 12-14 begun: TERM to pid $DPID before any episode"; kill -TERM $DPID; SENT=1; break
  fi
  sleep 5
done
while kill -0 $DPID 2>/dev/null; do sleep 5; done
[ $SENT = 1 ] || { hlog "seeds_ext_alt.sh pid $DPID ended on its own (see the lines above); nothing restarted"; exit 0; }
hlog "pid $DPID ended; restarting seeds_ext_alt.sh with ORDER=T2pub"
export ORDER=T2pub; exec bash /storage/wxu/done_c2/code/seeds_ext_alt.sh
