#!/bin/bash
# Hand-over from seeds_ext_t3t2.sh to seeds_ext_alt.sh (coordinator 12-28 18:30): the running T3 block seeds 6-8 is left
# untouched. If the T3/T2pub driver then starts T3 block seeds 9-11, it is stopped by TERM while its vLLM loads (its trap
# stops the server; no episode has started) and seeds_ext_alt.sh takes over (T2pub block seeds 3-5 next). If the T3 rule
# is met at seeds 0-8, the T3/T2pub driver goes on to T2pub by itself and nothing is changed.
# usage: DPID=<driver pid> nohup bash handoff_alt.sh > logs/handoff_alt.out 2>&1 &
set -u
X=/storage/wxu/done_c2/seeds_ext; LOG=$X/RUN_LOG_T3T2.txt; DPID=${DPID:?driver pid}
hlog() { echo "$(date '+%F %T') [handoff] $*" >> $LOG; echo "$(date '+%F %T') $*"; }
SENT=0
hlog "watching driver pid $DPID (order 12-28 18:30: T2pub block seeds 3-5 after T3 block seeds 6-8)"
while kill -0 $DPID 2>/dev/null; do
  if grep -q '\[ext T3\] block seeds 9-11 start' $LOG; then
    hlog "T3 block seeds 9-11 begun by seeds_ext_t3t2.sh: TERM to pid $DPID before any episode"; kill -TERM $DPID; SENT=1; break
  fi
  if grep -q '\[ext T2pub\] block seeds 3-5 start' $LOG; then hlog "T3 ended by its rule; seeds_ext_t3t2.sh goes on with T2pub"; exit 0; fi
  sleep 5
done
while kill -0 $DPID 2>/dev/null; do sleep 5; done
[ $SENT = 1 ] || { hlog "driver pid $DPID ended on its own (see the lines above); nothing handed over"; exit 0; }
hlog "driver pid $DPID ended; starting seeds_ext_alt.sh"
exec bash /storage/wxu/done_c2/code/seeds_ext_alt.sh
