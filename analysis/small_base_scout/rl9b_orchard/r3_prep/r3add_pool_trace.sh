#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -J dopt_r3add
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/b1/logs/r3add_%j.out
# r3 item 4 (coordinator 12-07 13:25): pool_r3_9b = pool_v1_9b + the initial states of the 495 already generated,
# unused, eligible v4 problems (select_r3add.py: T1 101, T2 139, T3 210, T4 45; no held-out group, no held-out id).
#   1. design #0 of every new problem re-solved with the solver bundle (test_v1 install on trace) and, for reference,
#      with trace's harness env (dopt.solver_check, every record)
#   2. add-on pool: `dopt_rl.pool build` on the new problems only, no run roots (initial states only), with the
#      pool_v1_9b settings (9B tokenizer c2022362, harness 55159df, impl pool.py da6a4803, k 2, answer cap 1,024,
#      think budget 8,000, k_recent 3)
#   3. merge_pool_r3.py: v1 entries unchanged; add-on entries only for problems the bundle check reproduced; s_P from
#      pool_v1_9b's family units; episodes/ = hard links of both
#   4. Drive copy gdrive:dopt_backup/trace/scratch/dopt/b1/pool_r3_9b (gbk.sh keep), the path stage 53 fetches
# Exit codes: 0 done, 2 output exists / inputs missing, 3 harness not 55159df, 4 build / merge failed, 5 relay failed.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
C=$S/code/b1_9b
A=$S/b1/r3add
P=$A/problems
V1=$S/b1/pool_v1_9b
ADD=$A/pool_add
OUT=$S/b1/pool_r3_9b
DREL=trace/scratch/dopt/b1/pool_r3_9b
PY=$S/envs/harness/bin/python
TOK=$S/hf/home/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
BUN=$S/bundle/test_v1
FILES="$P/T1/train_r3add.jsonl $P/T2/train_r3add.jsonl $P/T3/train_r3add.jsonl $P/T4/train_r3add.jsonl"
log() { echo "=== $(date '+%F %T') $*"; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 HF_HOME=$S/hf/home
[ "$(cat $C/harness/COMMIT 2>/dev/null)" = 55159df ] || { log "ABORT: $C/harness is not commit 55159df"; exit 3; }
[ -e $OUT ] && { log "ABORT: $OUT exists"; exit 2; }
for f in $FILES $V1/pool.jsonl $V1/family_units.json $BUN/env.sh $A/merge_pool_r3.py; do
  [ -s $f ] || { log "ABORT: $f missing"; exit 2; }
done
log "node $(hostname), $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"

# 1. solver checks (every record)
( export DOPT_CODE=$C/harness; source $BUN/env.sh; cd $C/harness
  $DOPT_PY -m dopt.solver_check $FILES --per family --n 100000 --out $A/check_bundle.json > $A/check_bundle.log 2>&1 )
log "bundle check rc $?: $(tail -1 $A/check_bundle.log)"
( export PYTHONPATH=$C/harness DOPT_PYTHON=$PY LD_LIBRARY_PATH=$S/envs/harness/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  cd $C/harness
  $PY -m dopt.solver_check $FILES --per family --n 100000 --out $A/check_env.json > $A/check_env.log 2>&1 )
log "harness-env check rc $?: $(tail -1 $A/check_env.log)"
[ -s $A/check_bundle.json ] || { log "ABORT: no bundle check output"; exit 4; }

# 2. add-on pool (initial states only)
if [ ! -s $ADD/pool.jsonl ]; then
  ( export PYTHONPATH=$C/harness:$C/impl DOPT_PYTHON=$PY LD_LIBRARY_PATH=$S/envs/harness/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
    cd $C/harness
    $PY -m dopt_rl.pool build --problems $FILES --tokenizer $TOK --out $ADD --k-calls 2 --answer-cap 1024 \
        --think-budget 8000 --k-recent 3 --workers 16 > $A/pool_add_build.log 2>&1 )
  rc=$?
  [ $rc -eq 0 ] && [ -s $ADD/pool.jsonl ] || { log "ABORT: add-on build rc $rc ($(tail -3 $A/pool_add_build.log | tr '\n' ' '))"; exit 4; }
fi
log "add-on pool: $(wc -l < $ADD/pool.jsonl) entries"

# 3. merge
rm -rf $OUT.tmp && mkdir -p $OUT.tmp/episodes
cp -al $V1/episodes/. $OUT.tmp/episodes/ && cp -al $ADD/episodes/. $OUT.tmp/episodes/ || { log "ABORT: episodes link failed"; exit 4; }
( export PYTHONPATH=$C/harness:$C/impl LD_LIBRARY_PATH=$S/envs/harness/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  $PY $A/merge_pool_r3.py $V1 $ADD $OUT.tmp $A/check_bundle.json > $A/merge.log 2>&1 ) \
  || { log "ABORT: merge failed ($(tail -3 $A/merge.log | tr '\n' ' '))"; exit 4; }
sha1sum $OUT.tmp/pool.jsonl | cut -c1-40 > $OUT.tmp/pool.sha1
mv $OUT.tmp $OUT
log "pool_r3_9b: $(wc -l < $OUT/pool.jsonl) entries, sha1 $(cat $OUT/pool.sha1); $(head -1 $A/merge.log)"

# 4. Drive copy
~/bin/gbk.sh $OUT $DREL keep > $A/relay.log 2>&1 || { log "relay failed (see $A/relay.log)"; exit 5; }
log "relayed to gdrive:dopt_backup/$DREL"
log done
