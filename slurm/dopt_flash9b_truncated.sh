#!/bin/bash
# Flash 9B set (12-04 11:15): the 150 episodes the credit cut mid-run. Each .partial log is complete up to its last
# decision (header, supplied, decisions, footer with failed null), i.e. a truncated episode like tier A's. Copied as
# flash9b_truncated/teacher_dsv41f/<episode>.jsonl (logs with at least one decision), footer score written
# (dopt/scripts/score_truncated.py), replay-verified, manifested, Drive (md5) and a home archive. The originals stay
# in flash9b_unfinished for resuming if credit is added.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
PY=$S/envs/harness/bin/python
V4=$S/data/families/v4
U=$S/runs/harness/flash9b_unfinished/teacher_dsv41f
T=$S/runs/harness/flash9b_truncated
H=$HOME/dopt/runs/flash9b
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp PYTHONUNBUFFERED=1
cd /trace/home/wxu2/dopt/repo/harness
log() { echo "=== $(date '+%F %T') $*"; }
PROBS=$V4/T1/train.jsonl,$V4/T2/train.jsonl,$V4/T3/train.jsonl,$V4/T4/train.jsonl
mkdir -p $T/teacher_dsv41f
for p in $U/*.jsonl.partial; do
  b=$(basename ${p%.partial})
  grep -q '"type": "decision"' "$p" && cp "$p" $T/teacher_dsv41f/$b
done
log "truncated episodes: $(ls $T/teacher_dsv41f/*.jsonl | wc -l)"
$PY dopt/scripts/score_truncated.py $T/teacher_dsv41f
$PY -m dopt.cli verify --episodes $T --problems $PROBS --workers 40 --out $H/verify_truncated.json > $H/logs/verify_truncated.log 2>&1
log "verify: $(tail -1 $H/logs/verify_truncated.log)"
$PY -m dopt.flash_balance manifest --episodes $T --plan $H/plan_all.tsv --verify $H/verify_truncated.json --out $H/manifest_truncated
log "manifest: $(sed -n 3p $H/manifest_truncated.md)"
cp $H/manifest_truncated.* $H/verify_truncated.json $T/
$HOME/bin/rclone sync $T gdrive:dopt_backup/trace/scratch/dopt/runs/harness/flash9b_truncated --contimeout 20s --timeout 300s
~/bin/gbk.sh $T trace/scratch/dopt/runs/harness/flash9b_truncated keep > $H/logs/gbk_truncated.log 2>&1
log "drive: $(tail -1 $H/logs/gbk_truncated.log)"
tar czf $H/flash9b_truncated.tar.gz -C $S/runs/harness flash9b_truncated && log "home archive $(du -h $H/flash9b_truncated.tar.gz | cut -f1)"
log "done"
