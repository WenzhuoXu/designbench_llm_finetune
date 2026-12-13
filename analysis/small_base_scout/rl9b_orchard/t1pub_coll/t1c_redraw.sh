#!/bin/bash
# T1pub collection (coordinator 12-13 09:4x): the draw over both phases (lab27_draw_t1c.py: round 5's draw with repair-
# and improve-phase prefixes alike, all nine circuits) on the pool of t1c_prep.sh, same arguments as its round-5 draw
# (PER_PROB 8, order 3080.., pick rounds 32.., first 370 rows, seed-1/2 logs). The improve-only states file t1c_prep.sh
# wrote is kept as states_t1pub_improveonly.jsonl. MD5SUMS_t1c rewritten. Exit 0 done; 2 no pool; 6 draw failed.
set -uo pipefail
source /home/wxu/dopt_9b/t1pub/coll/t1c_env.sh
ST=$C/states_t1pub.jsonl
log() { echo "=== $(date '+%F %T') [t1c redraw] $*" | tee -a $C/LOG.txt; }
[ -s $C/pool/pool.jsonl ] || { log "ABORT: no pool"; exit 2; }
if [ -s $ST ] && [ ! -e $C/states_t1pub_improveonly.jsonl ]; then
  mv $ST $C/states_t1pub_improveonly.jsonl; [ -e $C/draw_summary.json ] && mv $C/draw_summary.json $C/draw_summary_improveonly.json
fi
rm -f $ST
$HPY $C/lab27_draw_t1c.py $C/pool none $ST 8 /dev/null 3080 32 T1pub 370 '__s[12]\.jsonl$' > $C/draw_summary_t1c.json 2> $C/logs/draw_t1c.log \
  || { log "ABORT: draw failed ($(tail -2 $C/logs/draw_t1c.log | tr '\n' ' ' | cut -c1-300))"; rm -f $ST; exit 6; }
n=$(wc -l < $ST)
(cd $C && md5sum lab27_collect.py states_t1pub.jsonl pool/pool.jsonl t1c_drc.sh t1c_env.sh > MD5SUMS_t1c.new && mv MD5SUMS_t1c.new MD5SUMS_t1c)
log "states (both phases): $n ($(tr -d '\n ' < $C/draw_summary_t1c.json | grep -o '"per_phase":{[^}]*}')); units g27 $((2 * n)), step-4 (cs3 role) $((3 * n)); MD5SUMS_t1c rewritten"
exit 0
