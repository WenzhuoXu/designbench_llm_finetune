#!/bin/bash
# lab27 ROUND 5, phase B (run by stage 81 after phase A): pool and states from the step-4 model's own episodes on the
# v4.2 T4 and T2pub train problems. r4_states.sh with: harness lab27/r5/harness_r5 (T4 = ThermalEnvR2 rev2, T2pub), both
# problem files, r5_pool.py (the build's own s_P; unscored logs kept), and the round-4 draw applied to each family:
#  1. r5work/pool_src/lab27s4_qwen35_9b: hard links of the seed-1/2 episodes of phase A (seed 0 is not drawn from, as in
#     round 4). Every T4 episode header must name the rev2 solver (t4_thermal_r2.is_rev2_header); else exit 2.
#  2. r5work/pool: r5_pool.py on the 100 train problems with the 9B tokenizer: replay-verified by re-solving every call
#     (on rev2 for T4), cut at the first mismatch, prefixes upto 1..t_m, the learner's settings (think 8,000, k_recent 3,
#     answer cap 1,024, k 2).
#  3. lab27/states_lab27_r5.jsonl: lab27_draw_r4.py (round 4's draw: PER_PROB 8, improve phase, >= 6 calls left, one
#     state per (episode, calls), spread over calls left; first 370 rows of the order) once per family: T4 with order
#     2340.. (round 4 ended at 2339), T2pub with order 2710..; pick rounds 32.. for both; T4's rows first. Units per
#     state as round 4: 2 27B, 3 step-4 ("cs3" role).
#  4. MD5SUMS_r5c (lab27_collect.py, states, pool.jsonl, lab27_chain_r5.sh) for the collection's input check; Drive copy.
# Each step is skipped when its output exists. Exit 0 done; 2 inputs; 4 pool build failed; 6 draw failed / no state.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; R5=$L/r5; WK=$L/r5work; G=$WK/gen
H=$R5/harness_r5; IMPL=$R9/impl; SOLV=$W/dopt/solvers
PF_T4=$R5/data/T4_v42_train_prelim.jsonl; PF_T2pub=$R5/data/T2pub_v1_train.jsonl
TOK=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
ST=$L/states_lab27_r5.jsonl; NST=370
log() { echo "$(date '+%F %T') [lab27r5 states] $*" | tee -a $R5/LOG.txt; }
RH=$HOME
[ -e $G/GEN_DONE ] || { log "ABORT: $G/GEN_DONE missing"; exit 2; }
[ -s $H/dopt/families/t4_thermal_r2/env.py ] || { log "ABORT: $H has no t4_thermal_r2"; exit 2; }
export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL DOPT_PYTHON=$DOPT_PY
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 HOME=$W/cache/home_r3b XDG_CACHE_HOME=$W/cache/xdg
export TMPDIR=/tmp/lab27r5_states_${SLURM_JOB_ID:-$$}; mkdir -p $TMPDIR $WK/logs
trap 'rm -rf $TMPDIR' EXIT
NC=${SLURM_CPUS_ON_NODE:-$(nproc)}; NW=$(( NC - 4 )); [ $NW -gt 64 ] && NW=64; [ $NW -lt 1 ] && NW=1
# 1. seed-1/2 episodes, rev2 headers
SRC=$WK/pool_src/lab27s4_qwen35_9b
if [ ! -e $WK/pool/pool.jsonl ]; then
  rm -rf $WK/pool_src && mkdir -p $SRC
  for F in T4 T2pub; do find $G/runs/sft/episodes_$F -maxdepth 2 -name '*__s[12].jsonl' -exec ln {} $SRC/ \; ; done
  n0=$(find $G/runs/sft -maxdepth 3 -name '*__s0.jsonl' | wc -l); n12=$(ls $SRC | wc -l)
  log "episodes: seed 1/2 $n12 linked into $SRC (T4 $(ls $SRC | grep -c '^T4_'), T2pub $(ls $SRC | grep -c '^T2pub_'); seed 0: $n0, not used)"
  [ $n12 -gt 0 ] || { log "ABORT: no seed-1/2 episode"; exit 2; }
  cd $H
  REV=$($DOPT_PY -c "
import glob, json, sys
from dopt.families.t4_thermal_r2 import is_rev2_header
bad = [p for p in sorted(glob.glob('$SRC/T4_*.jsonl')) if not is_rev2_header(json.loads(open(p).readline()))]
print(len(glob.glob('$SRC/T4_*.jsonl')), len(bad), bad[:3])
sys.exit(1 if bad else 0)") || { log "ABORT: T4 episode headers not on rev2: $REV"; exit 2; }
  log "T4 episode headers on rev2: $REV (files, not rev2, examples)"
  # 2. pool
  rm -rf $WK/pool.tmp; mkdir -p $WK/pool.tmp
  log "pool build: $NW workers on $(hostname -s)"
  $DOPT_PY $R5/r5_pool.py --problems $PF_T4 $PF_T2pub --runs $WK/pool_src --tokenizer $TOK --out $WK/pool.tmp \
    --k-calls 2 --answer-cap 1024 --think-budget 8000 --k-recent 3 --workers $NW > $WK/logs/pool_build.log 2>&1
  rc=$?
  [ $rc -eq 0 ] && [ -s $WK/pool.tmp/pool.jsonl ] || { log "ABORT: pool build rc=$rc ($(tail -3 $WK/logs/pool_build.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  sha1sum $WK/pool.tmp/pool.jsonl | cut -c1-40 > $WK/pool.tmp/pool.sha1
  mv $WK/pool.tmp $WK/pool
  log "pool: $(wc -l < $WK/pool/pool.jsonl) entries, sha1 $(cut -c1-12 $WK/pool/pool.sha1); $(tr -d '\n ' < $WK/logs/pool_build.log | grep -o '"episodes":{[^}]*}' | head -1)"
fi
# 3. draw, once per family
if [ ! -s $ST ]; then
  for X in "T4 2340" "T2pub 2710"; do
    set -- $X
    $DOPT_PY $R5/lab27_draw_r4.py $WK/pool none $WK/states_$1.jsonl 8 /dev/null $2 32 $1 $NST '__s[12]\.jsonl$' > $WK/draw_summary_$1.json 2> $WK/logs/draw_$1.log \
      || { log "ABORT: draw $1 failed ($(tail -2 $WK/logs/draw_$1.log | tr '\n' ' ' | cut -c1-300))"; rm -f $WK/states_$1.jsonl; exit 6; }
    n=$(wc -l < $WK/states_$1.jsonl)
    log "states $1: $n ($(tr -d '\n ' < $WK/draw_summary_$1.json | cut -c1-200))"
    [ $n -eq $NST ] || log "note: $1 has $n states, fewer than $NST (the episodes hold fewer eligible states)"
  done
  cat $WK/states_T4.jsonl $WK/states_T2pub.jsonl > $ST.tmp && mv $ST.tmp $ST
  n=$(wc -l < $ST)
  [ $n -ge 1 ] || { log "ABORT: no state drawn"; rm -f $ST; exit 6; }
  log "states: $n in $ST"
fi
# 4. input check for the collection, Drive copy
(cd $L && md5sum lab27_collect.py states_lab27_r5.jsonl r5work/pool/pool.jsonl lab27_chain_r5.sh > .MD5SUMS_r5c.new && mv .MD5SUMS_r5c.new MD5SUMS_r5c)
n=$(wc -l < $ST)
log "MD5SUMS_r5c written; units: g27 $((2 * n)), step-4 (cs3 role) $((3 * n))"
HOME=$RH $RH/bin/gbk.sh $WK/pool orchard/home/lab27r5/pool keep >> $R5/backup.log 2>&1 && cp $ST $WK/draw_summary_*.json $R5/ \
  && log "pool backed up (orchard/home/lab27r5/pool)"
exit 0
