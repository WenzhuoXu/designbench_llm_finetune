#!/bin/bash
# T1pub collection, pool rebuild (coordinator 12-13 10:3x): coll/pool2 = t1c_pool2.py on the same 18 seed-1/2 episodes and
# settings as coll/pool (j3547), cutting an episode only where a re-solved result differs (every call re-solved again);
# then the cap-42 draw to the 370 budget (lab27_draw_t1c.py, both phases, nine circuits, >= 6 calls left, same generator
# and round offset 32, order 6000..) -> states_p42b.jsonl. states_t1pub.jsonl = the 22 block-1 states as they are (their
# units run now and stay in the collection), then the new draw in its order without the states already among the 22
# (same episode and calls). The new states' logs are pool/episodes files (pool2 writes byte-identical copies; checked).
# MD5SUMS_t1c rewritten over pool2/pool.jsonl. Exit 0; 4 build failed; 5 episode files differ; 6 draw/merge failed.
set -uo pipefail
source /home/wxu/dopt_9b/t1pub/coll/t1c_env.sh
ST=$C/states_t1pub.jsonl; NST=370; PER=$(( (NST + 8) / 9 )); N1=$(cat $C/N_FIRST)
log() { echo "=== $(date '+%F %T') [t1c rebuild] $*" | tee -a $C/LOG.txt; }
if [ ! -s $C/pool2/pool.jsonl ]; then
  rm -rf $C/pool2.tmp; mkdir -p $C/pool2.tmp
  log "pool2 build: 18 episodes, every call re-solved, cut only on result differences; 18 workers"
  $HPY $C/t1c_pool2.py --problems $C/data/train.jsonl --runs $C/pool_src --tokenizer $M9 --out $C/pool2.tmp \
    --k-calls 2 --answer-cap 1024 --think-budget 8000 --k-recent 3 --workers 18 > $C/logs/pool2_build.log 2>&1
  rc=$?
  [ $rc -eq 0 ] && [ -s $C/pool2.tmp/pool.jsonl ] || { log "ABORT: pool2 build rc=$rc ($(tail -3 $C/logs/pool2_build.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  mv $C/pool2.tmp $C/pool2
fi
log "pool2: $($HPY -c "import json; r = json.load(open('$C/pool2/pool_report.json')); print(r['n_prefixes'], 'prefixes;', r['episodes'], r['by_source'], r['by_stratum'])")"
for f in $C/pool2/episodes/*.jsonl; do
  cmp -s $f $C/pool/episodes/$(basename $f) || { log "ABORT: $(basename $f) differs between pool2 and pool"; exit 5; }
done
log "pool2 episode files: $(ls $C/pool2/episodes | wc -l), identical to pool/episodes"
$HPY $C/lab27_draw_t1c.py $C/pool2 none $C/states_p42b.jsonl $PER /dev/null 6000 32 T1pub $NST '__s[12]\.jsonl$' \
  > $C/draw_summary_p42b.json 2> $C/logs/draw_p42b.log || { log "ABORT: draw failed ($(tail -2 $C/logs/draw_p42b.log | tr '\n' ' ' | cut -c1-300))"; exit 6; }
log "draw p42b (PER_PROB $PER, budget $NST): $(wc -l < $C/states_p42b.jsonl) states; $(tr -d '\n ' < $C/draw_summary_p42b.json | grep -o '"per_phase":{[^}]*}'); per problem: $(tr -d '\n ' < $C/draw_summary_p42b.json | grep -o '"per_problem_phase":{[^}]*}[^}]*}[^}]*}[^}]*}[^}]*}[^}]*}[^}]*}[^}]*}[^}]*}}')"
$HPY -c "
import json
A = [json.loads(l) for l in open('$ST')][:$N1]
B = [json.loads(l) for l in open('$C/states_p42b.jsonl')]
keys = {(r['log'], r['calls']) for r in A}
add = [r for r in B if (r['log'], r['calls']) not in keys]
assert max(r['order'] for r in A) < min(r['order'] for r in add)
rows = A + add
assert len({r['sid'] for r in rows}) == len(rows)
with open('$ST.tmp', 'w', encoding='utf-8', newline='\n') as f:
    for r in rows:
        f.write(json.dumps(r, sort_keys=True) + '\n')
print(len(A), len(add), len(rows), len(B) - len(add))
" > $C/logs/merge_b.out 2>&1 || { log "ABORT: merge failed ($(tail -2 $C/logs/merge_b.out))"; exit 6; }
cp $ST $C/states_t1pub_cut1.jsonl
mv $ST.tmp $ST
read nA nadd n nboth < $C/logs/merge_b.out
(cd $C && md5sum lab27_collect.py states_t1pub.jsonl pool2/pool.jsonl t1c_drc.sh t1c_env.sh > MD5SUMS_t1c.new && mv MD5SUMS_t1c.new MD5SUMS_t1c)
log "states_t1pub.jsonl: $n = block 1 $nA + new draw $nadd (new-draw states already in block 1: $nboth); units g27 $((2 * n)), step-4 $((3 * n)); MD5SUMS_t1c rewritten (previous list kept as states_t1pub_cut1.jsonl)"
exit 0
