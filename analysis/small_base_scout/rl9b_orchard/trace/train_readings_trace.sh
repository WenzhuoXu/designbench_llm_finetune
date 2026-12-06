#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -J dopt9b_tp_readings
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/runs/v4_train_sft9b/logs/readings_%j.out
# Coordinator 12-06 07:5x. Readings of the 9B train-pool episodes that exist anyway.
#   TAG=shard0: after the trace A40 shard (afterany:779700), on its finished episodes.
#   TAG=all:    after the final job (afterok:779753), on all 200, plus the pool's prefix counts and sha1.
# Per family, on the train problems these episodes cover:
#   - S_B / S_20 of SFT-9B r3 (method cs3_qwen35_9b_merged) beside the Flash teacher (teacher_dsv41f, v4 train episodes
#     in runs/harness/v4/teacher_<F>) on the same problems, dopt.rescore against the 4 v4 train files (scale of record, and log q);
#   - start_readings.py behaviour readings of both arms on those problems.
# Output: $OUT/readings/$TAG/READINGS.md (+ Drive copy).
set -uo pipefail
TAG=${TAG:?TAG unset}
S=/trace/scratch/biosimmlab/wxu2/dopt
C=$S/code/b1_9b
H=$C/harness
PY=$S/envs/harness/bin/python
V4=$S/data/families/v4
OUT=$S/runs/v4_train_sft9b
R=$OUT/readings/$TAG
RC=${RCLONE:-$HOME/bin/rclone}
M=${M:-cs3_qwen35_9b_merged}
T=teacher_dsv41f
EPD=${EPD:-$OUT/episodes/$M}
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp PYTHONPATH=$H LD_LIBRARY_PATH=$S/envs/harness/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
log() { echo "=== $(date '+%F %T') [readings $TAG] $*"; }
rm -rf $R; mkdir -p $R/r3/$M $R/teacher/$T
n=0
for p in $EPD/*__s0.jsonl; do
  [ -s "$p" ] || continue
  b=$(basename $p); F=${b%%_*}
  tp=$S/runs/harness/v4/teacher_$F/$T/$b
  ln -s $p $R/r3/$M/$b
  [ -s $tp ] && ln -s $tp $R/teacher/$T/$b || log "no teacher episode for $b"
  n=$((n + 1))
done
log "$n finished r3 train episodes in $EPD ($(ls $EPD/*.partial 2>/dev/null | wc -l) partial), $(ls $R/teacher/$T | wc -l) teacher episodes on the same problems"
[ $n -gt 0 ] || { log "ABORT: no finished episodes"; exit 2; }
$PY -m dopt.rescore score --episodes $R/r3 --episodes $R/teacher \
  --problems $V4/T1/train.jsonl --problems $V4/T2/train.jsonl --problems $V4/T3/train.jsonl --problems $V4/T4/train.jsonl \
  --pair $M:$T --out $R/rescore > $R/rescore.log 2>&1 || { log "ABORT: rescore failed: $(tail -3 $R/rescore.log)"; exit 3; }
{
  echo "# 9B train-pool readings: $TAG ($(date '+%F %T'))"
  echo
  echo "$n finished SFT-9B r3 train episodes; teacher = Flash ($T) v4 train episodes on the same problems, seed 0."
  echo
  echo "## S on the train problems, r3 ($M) vs Flash teacher, per problem (dopt.rescore, v4 train files)"
  echo
  $PY -I $C/scripts/train_vs_teacher.py $R/rescore.json $M $T
  echo
  echo "## Behaviour readings (start_readings.py; its S_B column is the footer value)"
  echo
  $PY -I $C/scripts/start_readings.py --episodes $R/r3 --episodes $R/teacher
  if [ "$TAG" = all ]; then
    P=$S/b1/pool_v1_9b
    echo "## pool_v1_9b"
    echo
    echo "pool.jsonl sha1 $(sha1sum < $P/pool.jsonl | cut -c1-40); pool.sha1 file: $(cat $P/pool.sha1 2>/dev/null | head -c 200)"
    echo
    $PY -I -c "
import json
d = json.load(open('$P/pool_report.json'))
for k in ('n_prefixes', 'n_files', 'episodes', 'by_source', 'family_units', 'prompt_len_median', 'settings', 'runs'):
    print('-', k, json.dumps(d.get(k)))
print()
print('| stratum | prefixes |'); print('|---|---|')
for k, v in sorted(d.get('by_stratum', {}).items()):
    print('| %s | %s |' % (k, v))
"
  fi
} > $R/READINGS.md 2> $R/readings.err
$RC copy $R gdrive:dopt_backup/trace/scratch/dopt/runs/v4_train_sft9b/readings/$TAG --exclude 'r3/**' --exclude 'teacher/**' --contimeout 30s --timeout 120s \
  >> $R/relay.log 2>&1 && log "relayed to Drive"
log "READINGS READY: $R/READINGS.md ($(wc -l < $R/READINGS.md) lines; stderr $(wc -c < $R/readings.err) bytes)"
