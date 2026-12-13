#!/bin/bash
# T1pub collection, pool rebuild v3 (coordinator 12-13 10:3x; t1c_rebuild2b.sh with the render check of lab27_collect_t1c.py: the 27B gets the student's view of past assistant turns, so HoiLee_AFFC s1 prefixes are no longer excluded; draw p42c; output states_t1pub_v3.jsonl): coll/pool2 = t1c_pool2.py on the same 18 seed-1/2 episodes and
# settings as coll/pool (j3547), cutting an episode only where a re-solved result differs (every call re-solved again);
# then the cap-42 draw to the 370 budget (lab27_draw_t1c.py, both phases, nine circuits, >= 6 calls left, same generator
# and round offset 32, order 6000..) -> states_p42c.jsonl. states_t1pub.jsonl = the 22 block-1 states as they are (their
# units run now and stay in the collection), then the new draw in its order without the states already among the 22
# (same episode and calls). The new states' logs are pool/episodes files (pool2 writes byte-identical copies; checked).
# Render check (t1c_render_filter.py) on every pool2 entry; failures go to the draw's exclusion file. Output
# states_t1pub_v2.jsonl (A = the live 21-state list); the live list and MD5SUMS_t1c are not touched. Exit 0; 4 build; 5 files; 6 draw.
set -uo pipefail
source /home/wxu/dopt_9b/t1pub/coll/t1c_env.sh
ST=$C/states_t1pub.jsonl; NST=370; PER=$(( (NST + 8) / 9 )); N1=$(cat $C/N_FIRST)
log() { echo "=== $(date '+%F %T') [t1c rebuild3] $*" | tee -a $C/LOG.txt; }
if [ ! -s $C/pool2/pool.jsonl ]; then
  rm -rf $C/pool2.tmp; mkdir -p $C/pool2.tmp   # a stopped j3551 left a partial build
  log "pool2 build: 18 episodes, every call re-solved, cut only on result differences; 18 workers"
  $HPY $C/t1c_pool2.py --problems $C/data/train.jsonl --runs $C/pool_src --tokenizer $M9 --out $C/pool2.tmp \
    --k-calls 2 --answer-cap 1024 --think-budget 8000 --k-recent 3 --workers 18 > $C/logs/pool2_build.log 2>&1
  rc=$?
  [ $rc -eq 0 ] && [ -s $C/pool2.tmp/pool.jsonl ] || { log "ABORT: pool2 build rc=$rc ($(tail -3 $C/logs/pool2_build.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  mv $C/pool2.tmp $C/pool2
fi
log "pool2: $($HPY -c "import json; r = json.load(open('$C/pool2/pool_report.json')); print(r['n_prefixes'], 'prefixes;', r['episodes'], r['by_source'], r['by_stratum'])")"
for f in $C/pool2/episodes/*.jsonl; do
  b=$(basename $f)
  case $b in
    *__pool_initial.jsonl) $HPY -c "import json, sys; L = lambda p: [json.loads(l) for l in open(p)]; a, c = L(sys.argv[1]), L(sys.argv[2]); [x.pop('created', None) for x in a + c]; sys.exit(0 if json.dumps(a, sort_keys=True) == json.dumps(c, sort_keys=True) else 1)" $f $C/pool/episodes/$b \
        || { log "ABORT: $b differs between pool2 and pool beyond its created timestamp"; exit 5; } ;;
    *) cmp -s $f $C/pool/episodes/$b || { log "ABORT: $b differs between pool2 and pool"; exit 5; } ;;
  esac
done
log "pool2 episode files: $(ls $C/pool2/episodes | wc -l): the 18 episode logs byte-identical to pool/episodes, the 9 initial-state files identical apart from created"
PYTHONPATH=$H:$C $HPY $C/t1c_render_filter2.py $C/pool2 $C/pool2/pool.jsonl $M27 $M9 $C/excl_render2_pool2.jsonl > $C/logs/render2_pool2.out 2> $C/logs/render2_pool2.log \
  || { log "ABORT: render check failed ($(tail -2 $C/logs/render2_pool2.log | tr '\n' ' ' | cut -c1-300))"; exit 6; }
log "render check of pool2 entries (lab27_collect check_render): $(tail -1 $C/logs/render2_pool2.out | cut -c1-400)"
$HPY $C/lab27_draw_t1c.py $C/pool2 none $C/states_p42c.jsonl $PER $C/excl_render2_pool2.jsonl 6000 32 T1pub $NST '__s[12]\.jsonl$' \
  > $C/draw_summary_p42c.json 2> $C/logs/draw_p42c.log || { log "ABORT: draw failed ($(tail -2 $C/logs/draw_p42c.log | tr '\n' ' ' | cut -c1-300))"; exit 6; }
log "draw p42c (PER_PROB $PER, budget $NST): $(wc -l < $C/states_p42c.jsonl) states; $(tr -d '\n ' < $C/draw_summary_p42c.json | grep -o '"per_phase":{[^}]*}'); per problem: $(tr -d '\n ' < $C/draw_summary_p42c.json | grep -o '"per_problem_phase":{[^}]*}[^}]*}[^}]*}[^}]*}[^}]*}[^}]*}[^}]*}[^}]*}[^}]*}}')"
$HPY -c "
import json
A = [json.loads(l) for l in open('$ST')]
B = [json.loads(l) for l in open('$C/states_p42c.jsonl')]
keys = {(r['log'], r['calls']) for r in A}
add = [r for r in B if (r['log'], r['calls']) not in keys]
assert max(r['order'] for r in A) < min(r['order'] for r in add)
rows = A + add
assert len({r['sid'] for r in rows}) == len(rows)
with open('$ST.tmp', 'w', encoding='utf-8', newline='\n') as f:
    for r in rows:
        f.write(json.dumps(r, sort_keys=True) + '\n')
print(len(A), len(add), len(rows), len(B) - len(add))
" > $C/logs/merge_c.out 2>&1 || { log "ABORT: merge failed ($(tail -2 $C/logs/merge_c.out))"; exit 6; }
mv $ST.tmp $C/states_t1pub_v3.jsonl
read nA nadd n nboth < $C/logs/merge_c.out
log "states_t1pub_v3.jsonl: $n = block 1 $nA (render check passed) + new draw $nadd (new-draw states already in block 1: $nboth); units g27 $((2 * n)), step-4 $((3 * n)); installed later (the live list stays until the running driver ends)"
exit 0
