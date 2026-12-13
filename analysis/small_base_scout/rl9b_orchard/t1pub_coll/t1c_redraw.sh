#!/bin/bash
# T1pub collection (coordinator 12-13 09:4x and 10:0x): the draw over both phases (lab27_draw_t1c.py: round 5's draw with
# repair- and improve-phase prefixes alike, all nine circuits, >= 6 calls left, same generator and seed) on the pool of
# t1c_prep.sh, twice:
#  A. PER_PROB 8 (round 5's cap), order 3080.. -> states_p8.jsonl (72 states if every circuit holds 8);
#  B. the family budget: PER_PROB ceil(370 / 9) = 42 (or every eligible prefix of a circuit that holds fewer), first 370
#     rows of the order, order 4000.. -> states_p42.jsonl.
# states_t1pub.jsonl = A as drawn, then B's rows in B's order whose (episode, calls) is not in A, up to 370 states; the
# collection runs A's states first (lab27_collect.py sorts by order; t1c_chain3.sh takes them as a block). The improve-only
# file of t1c_prep.sh is kept as states_t1pub_improveonly.jsonl. MD5SUMS_t1c rewritten. Exit 0; 2 no pool; 6 draw failed.
set -uo pipefail
source /home/wxu/dopt_9b/t1pub/coll/t1c_env.sh
ST=$C/states_t1pub.jsonl; NST=370; NPROB=9; PER=$(( (NST + NPROB - 1) / NPROB ))
log() { echo "=== $(date '+%F %T') [t1c redraw] $*" | tee -a $C/LOG.txt; }
[ -s $C/pool/pool.jsonl ] || { log "ABORT: no pool"; exit 2; }
if [ -s $ST ] && [ ! -e $C/states_t1pub_improveonly.jsonl ]; then
  mv $ST $C/states_t1pub_improveonly.jsonl; [ -e $C/draw_summary.json ] && mv $C/draw_summary.json $C/draw_summary_improveonly.json
fi
rm -f $ST
for X in "p8 8 3080" "p42 $PER 4000"; do
  set -- $X
  $HPY $C/lab27_draw_t1c.py $C/pool none $C/states_$1.jsonl $2 /dev/null $3 32 T1pub $NST '__s[12]\.jsonl$' > $C/draw_summary_$1.json 2> $C/logs/draw_$1.log \
    || { log "ABORT: draw $1 failed ($(tail -2 $C/logs/draw_$1.log | tr '\n' ' ' | cut -c1-300))"; exit 6; }
  log "draw $1 (PER_PROB $2): $(wc -l < $C/states_$1.jsonl) states; $(tr -d '\n ' < $C/draw_summary_$1.json | grep -o '"per_phase":{[^}]*}'); short of PER_PROB: $(tr -d '\n ' < $C/draw_summary_$1.json | grep -o '"problems_short_of_per":{[^}]*}')"
done
$HPY -c "
import json
A = [json.loads(l) for l in open('$C/states_p8.jsonl')]
B = [json.loads(l) for l in open('$C/states_p42.jsonl')]
keys = {(r['log'], r['calls']) for r in A}
add = [r for r in B if (r['log'], r['calls']) not in keys][:$NST - len(A)]
rows = A + add
assert len({r['sid'] for r in rows}) == len(rows)
with open('$ST.tmp', 'w', encoding='utf-8', newline='\n') as f:
    for r in rows:
        f.write(json.dumps(r, sort_keys=True) + '\n')
print(len(A), len(add), len(rows), sum(1 for r in B if (r['log'], r['calls']) in keys))
" > $C/logs/merge.out 2>&1 || { log "ABORT: merge failed ($(tail -2 $C/logs/merge.out))"; exit 6; }
mv $ST.tmp $ST
read nA nadd n nboth < $C/logs/merge.out
(cd $C && md5sum lab27_collect.py states_t1pub.jsonl pool/pool.jsonl t1c_drc.sh t1c_env.sh > MD5SUMS_t1c.new && mv MD5SUMS_t1c.new MD5SUMS_t1c)
echo $nA > $C/N_FIRST
log "states_t1pub.jsonl: $n = A $nA + B $nadd (B rows already in A: $nboth); units g27 $((2 * n)), step-4 $((3 * n)); MD5SUMS_t1c rewritten"
exit 0
