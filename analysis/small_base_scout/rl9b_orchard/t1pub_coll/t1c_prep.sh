#!/bin/bash
# T1pub collection (coordinator 12-13 09:2x), prep on drc CPU: round 5's phase B (lab27/r5/r5_states.sh) on the 9 T1pub
# train circuits, from the step-4 model's episodes of drc j3543 (harness t1pub/repo, ngspice 44.2 sky130 tt).
#  1. coll/pool_src/lab27s4_qwen35_9b: hard links of the seed-1/2 episodes (seed 0 is not drawn from, as rounds 4-5).
#  2. coll/pool: t1c_pool.py (round 5's builder; s_P = |better - ordinary|, None until the file carries `ordinary`) on
#     coll/data/train.jsonl (= t1pub/data/train.jsonl md5 3114ee6f, the file the episode headers carry) with the 9B
#     tokenizer: every call re-solved, cut at the first mismatch, prefixes upto 1..t_m, the learner's settings (think
#     8,000, k_recent 3, answer cap 1,024, k 2).
#  3. coll/states_t1pub.jsonl: lab27_draw_r5.py (round 5's draw: PER_PROB 8, improve phase, >= 6 calls left, one state
#     per (episode, calls), spread over calls left; first 370 rows of the order; fewer if the pool holds fewer) with order
#     3080.. (round 5's T2pub ended at 3079) and pick rounds 32.. as round 5. Units per state as round 5: 2 27B, 3 step-4.
#  4. MD5SUMS_t1c (lab27_collect.py, states, pool.jsonl, t1c_drc.sh, t1c_env.sh) for the collection's input check.
# Each step is skipped when its output exists. Exit 0 done; 2 inputs; 4 pool build failed; 6 draw failed / no state.
set -uo pipefail
source /home/wxu/dopt_9b/t1pub/coll/t1c_env.sh
EP=$T/meas_s4train/runs/sft/episodes_T1pub/lab27s4_qwen35_9b; PF=$C/data/train.jsonl; ST=$C/states_t1pub.jsonl; NST=370
log() { echo "=== $(date '+%F %T') [t1c prep] $*" | tee -a $C/LOG.txt; }
NW=${NW:-16}
[ "$(md5sum < $PF | cut -c1-8)" = 3114ee6f ] || { log "ABORT: $PF is not train.jsonl 3114ee6f"; exit 2; }
[ "$(ls $EP | grep -c '__s[0-2]\.jsonl$')" -eq 27 ] && [ "$(ls $EP | grep -c partial)" -eq 0 ] || { log "ABORT: $EP does not hold 27 finished episodes"; exit 2; }
[ "$(md5sum < $C/lab27_collect.py | cut -c1-8)" = 2ed5d7ca ] || { log "ABORT: lab27_collect.py is not round 5's (2ed5d7ca)"; exit 2; }
SRC=$C/pool_src/lab27s4_qwen35_9b
if [ ! -e $C/pool/pool.jsonl ]; then
  rm -rf $C/pool_src && mkdir -p $SRC
  find $EP -maxdepth 1 -name '*__s[12].jsonl' -exec ln {} $SRC/ \;
  log "episodes: seed 1/2 $(ls $SRC | wc -l) linked into $SRC (seed 0: $(ls $EP | grep -c '__s0\.jsonl$'), not used)"
  rm -rf $C/pool.tmp; mkdir -p $C/pool.tmp
  cd $H
  log "pool build: $NW workers"
  $HPY $C/t1c_pool.py --problems $PF --runs $C/pool_src --tokenizer $M9 --out $C/pool.tmp \
    --k-calls 2 --answer-cap 1024 --think-budget 8000 --k-recent 3 --workers $NW > $C/logs/pool_build.log 2>&1
  rc=$?
  [ $rc -eq 0 ] && [ -s $C/pool.tmp/pool.jsonl ] || { log "ABORT: pool build rc=$rc ($(tail -3 $C/logs/pool_build.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  sha1sum $C/pool.tmp/pool.jsonl | cut -c1-40 > $C/pool.tmp/pool.sha1
  mv $C/pool.tmp $C/pool
  log "pool: $(wc -l < $C/pool/pool.jsonl) entries, sha1 $(cut -c1-12 $C/pool/pool.sha1); $(tr -d '\n ' < $C/logs/pool_build.log | grep -o '"episodes":{[^}]*}' | head -1)"
fi
FAM=$($HPY -c "import json; print(','.join(sorted({json.loads(l)['family_id'] for l in open('$C/pool/pool.jsonl')})))")
[ "$FAM" = T1pub ] || { log "ABORT: pool family ids '$FAM', T1pub expected"; exit 6; }
if [ ! -s $ST ]; then
  $HPY $C/lab27_draw_r5.py $C/pool none $ST 8 /dev/null 3080 32 T1pub $NST '__s[12]\.jsonl$' > $C/draw_summary.json 2> $C/logs/draw.log \
    || { log "ABORT: draw failed ($(tail -2 $C/logs/draw.log | tr '\n' ' ' | cut -c1-300))"; rm -f $ST; exit 6; }
  log "states: $(wc -l < $ST) ($(tr -d '\n ' < $C/draw_summary.json | cut -c1-300))"
fi
n=$(wc -l < $ST)
[ $n -ge 1 ] || { log "ABORT: no state drawn"; exit 6; }
(cd $C && md5sum lab27_collect.py states_t1pub.jsonl pool/pool.jsonl t1c_drc.sh t1c_env.sh > MD5SUMS_t1c.new && mv MD5SUMS_t1c.new MD5SUMS_t1c)
log "MD5SUMS_t1c written; states $n; units: g27 $((2 * n)), step-4 (cs3 role) $((3 * n))"
exit 0
