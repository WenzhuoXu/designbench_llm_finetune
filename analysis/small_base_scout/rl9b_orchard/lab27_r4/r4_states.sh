#!/bin/bash
# lab27 ROUND 4, phase B (run by stage 78 after phase A): pool and states from the step-3 model's own episodes.
#  1. r4work/pool_src/lab27s3_qwen35_9b: hard links of the seed-1/2 episodes of phase A (seed 0 is not used: rounds 1-3
#     drew from seed-0 episodes, of cs3).
#  2. r4work/pool: r4_pool.py (pool.py da6a4803's build, the builder of pool_v1_9b) on the 50 v4 T4 train problems with
#     the 9B tokenizer: replay-verified by re-solving every call, cut at the first mismatch, prefixes upto 1..t_m, the
#     learner's settings (think 8,000, k_recent 3, answer cap 1,024, k 2); s_P per problem from pool_r3h_9b.
#  3. lab27/states_lab27_r4.jsonl: lab27_draw_r4.py = round 3's draw (T4, PER_PROB 8, improve phase, >= 6 calls left,
#     one state per (episode, calls), spread over calls left), order 1970.. and pick rounds 24.. after round 3, cut to the
#     first 370 rows (round 3's count): 740 27B units, 1,110 step-3 units.
#  4. MD5SUMS_r4c (lab27_collect.py, states, pool.jsonl, lab27_chain_r4.sh) for the collection's input check; Drive copy.
# Each step is skipped when its output exists. Exit 0 done; 2 inputs; 4 pool build failed; 6 draw failed / too few states.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; R4=$L/r4; WK=$L/r4work; G=$WK/gen
H=$R9/harness; IMPL=$R9/impl; SOLV=$W/dopt/solvers
PF=$W/dopt/data/families/v4/T4/train.jsonl
TOK=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
ST=$L/states_lab27_r4.jsonl; NST=370
log() { echo "$(date '+%F %T') [lab27r4 states] $*" | tee -a $R4/LOG.txt; }
RH=$HOME
[ -e $G/GEN_DONE ] || { log "ABORT: $G/GEN_DONE missing"; exit 2; }
[ "$(cat $H/COMMIT 2>/dev/null)" = 55159df ] || { log "ABORT: $H is not harness 55159df"; exit 2; }
export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL DOPT_PYTHON=$DOPT_PY
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 HOME=$W/cache/home_r3b XDG_CACHE_HOME=$W/cache/xdg
export TMPDIR=/tmp/lab27r4_states_${SLURM_JOB_ID:-$$}; mkdir -p $TMPDIR $WK/logs
trap 'rm -rf $TMPDIR' EXIT
NC=${SLURM_CPUS_ON_NODE:-$(nproc)}; NW=$(( NC - 4 )); [ $NW -gt 64 ] && NW=64; [ $NW -lt 1 ] && NW=1
# 1. seed-1/2 episodes
SRC=$WK/pool_src/lab27s3_qwen35_9b
if [ ! -e $WK/pool/pool.jsonl ]; then
  rm -rf $WK/pool_src && mkdir -p $SRC
  find $G/runs/sft/episodes_T4 -maxdepth 2 -name '*__s[12].jsonl' -exec ln {} $SRC/ \;
  n0=$(find $G/runs/sft/episodes_T4 -maxdepth 2 -name '*__s0.jsonl' | wc -l); n12=$(ls $SRC | wc -l)
  log "episodes: seed 1/2 $n12 linked into $SRC (seed 0: $n0, not used)"
  [ $n12 -gt 0 ] || { log "ABORT: no seed-1/2 episode"; exit 2; }
  # 2. pool
  rm -rf $WK/pool.tmp; mkdir -p $WK/pool.tmp
  cd $H
  log "pool build: $NW workers on $(hostname -s)"
  $DOPT_PY $R4/r4_pool.py --problems $PF --runs $WK/pool_src --tokenizer $TOK --out $WK/pool.tmp --ref-pool $R9/pool_r3h_9b \
    --k-calls 2 --answer-cap 1024 --think-budget 8000 --k-recent 3 --workers $NW > $WK/logs/pool_build.log 2>&1
  rc=$?
  [ $rc -eq 0 ] && [ -s $WK/pool.tmp/pool.jsonl ] || { log "ABORT: pool build rc=$rc ($(tail -3 $WK/logs/pool_build.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  sha1sum $WK/pool.tmp/pool.jsonl | cut -c1-40 > $WK/pool.tmp/pool.sha1
  mv $WK/pool.tmp $WK/pool
  log "pool: $(wc -l < $WK/pool/pool.jsonl) entries, sha1 $(cut -c1-12 $WK/pool/pool.sha1); $(tr -d '\n ' < $WK/logs/pool_build.log | grep -o '"episodes":{[^}]*}' | head -1)"
fi
# 3. draw
if [ ! -s $ST ]; then
  $DOPT_PY $R4/lab27_draw_r4.py $WK/pool none $ST 8 /dev/null 1970 24 T4 $NST '__s[12]\.jsonl$' > $WK/draw_summary.json 2> $WK/logs/draw.log \
    || { log "ABORT: draw failed ($(tail -2 $WK/logs/draw.log | tr '\n' ' ' | cut -c1-300))"; rm -f $ST; exit 6; }
  n=$(wc -l < $ST)
  log "states: $n in $ST ($(tr -d '\n ' < $WK/draw_summary.json | cut -c1-200))"
  [ $n -ge 1 ] || { log "ABORT: no state drawn"; rm -f $ST; exit 6; }
  [ $n -eq $NST ] || log "note: $n states, fewer than $NST (the episodes hold fewer eligible states)"
fi
# 4. input check for the collection, Drive copy
(cd $L && md5sum lab27_collect.py states_lab27_r4.jsonl r4work/pool/pool.jsonl lab27_chain_r4.sh > .MD5SUMS_r4c.new && mv .MD5SUMS_r4c.new MD5SUMS_r4c)
n=$(wc -l < $ST)
log "MD5SUMS_r4c written; units: g27 $((2 * n)), step-3 (cs3 role) $((3 * n))"
HOME=$RH $RH/bin/gbk.sh $WK/pool orchard/home/lab27r4/pool keep >> $R4/backup.log 2>&1 && cp $ST $WK/draw_summary.json $R4/ \
  && log "pool backed up (orchard/home/lab27r4/pool)"
exit 0
