#!/bin/bash
# Flash 9B set, finalize (12-04 11:05): the OpenRouter account's own credit ($50 total) ran out at $7.61 of this
# run, although the key's limit reads $100. Finished episodes stay in flash9b/teacher_dsv41f; unfinished ones (a
# .partial log, with or without a failed final file) move to flash9b_unfinished/teacher_dsv41f, from which they
# resume at their last decision if credit is added (move them back, rerun slurm/dopt_flash9b_ext.sh).
# Then replay-verify the finished episodes, manifest, Drive (md5-checked) and a home archive.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
PY=$S/envs/harness/bin/python
V4=$S/data/families/v4
O=$S/runs/harness/flash9b
U=$S/runs/harness/flash9b_unfinished
H=$HOME/dopt/runs/flash9b
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=$S/cache/xdg HF_HOME=$S/hf/home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /trace/home/wxu2/dopt/repo/harness
log() { echo "=== $(date '+%F %T') $*"; }
PROBS=$V4/T1/train.jsonl,$V4/T2/train.jsonl,$V4/T3/train.jsonl,$V4/T4/train.jsonl
mkdir -p $U/teacher_dsv41f
D=$O/teacher_dsv41f
for p in $D/*.jsonl.partial; do
  [ -e "$p" ] || continue
  b=${p%.partial}
  mv "$p" $U/teacher_dsv41f/
  [ -e "$b" ] && mv "$b" $U/teacher_dsv41f/
done
for b in $D/*.jsonl; do      # a failed final file without a partial (failed before its first decision)
  tail -c 65536 "$b" | tail -1 | grep -q '"failed": null' || mv "$b" $U/teacher_dsv41f/
done
log "finished $(ls $D/*.jsonl | wc -l); unfinished $(ls $U/teacher_dsv41f/*.partial 2>/dev/null | wc -l) partial logs, $(ls $U/teacher_dsv41f/*.jsonl 2>/dev/null | wc -l) failed final files"
$PY -m dopt.cli verify --episodes $O --problems $PROBS --workers 40 --out $H/verify.json > $H/logs/verify.log 2>&1
log "verify: $(tail -1 $H/logs/verify.log)"
$PY -m dopt.flash_balance manifest --episodes $O --plan $H/plan_all.tsv --verify $H/verify.json --out $H/manifest
log "manifest: $(sed -n 3p $H/manifest.md)"
cp $H/manifest.* $H/verify.json $H/plan.tsv $H/plan_all.tsv $H/cost_ledger.tsv $H/balance_v4.json $H/balance_v4_problems.tsv $O/
cp $H/logs/teacher.log $O/teacher.log
# the 20-min relay put episodes on Drive that later failed or resumed: make the Drive folder match (Drive trash keeps
# what sync removes), then the md5-checked copy
$HOME/bin/rclone sync $O gdrive:dopt_backup/trace/scratch/dopt/runs/harness/flash9b --contimeout 20s --timeout 300s \
    > $H/logs/sync.log 2>&1; log "drive sync exit $?"
~/bin/gbk.sh $O trace/scratch/dopt/runs/harness/flash9b keep > $H/logs/gbk.log 2>&1
log "drive finished: $(grep -E 'OK|FAIL|ok|done' $H/logs/gbk.log | tail -1)"
~/bin/gbk.sh $U trace/scratch/dopt/runs/harness/flash9b_unfinished keep >> $H/logs/gbk.log 2>&1
log "drive unfinished: $(tail -1 $H/logs/gbk.log)"
tar czf $H/flash9b_episodes.tar.gz -C $S/runs/harness flash9b && log "home archive $(du -h $H/flash9b_episodes.tar.gz | cut -f1)"
tar czf $H/flash9b_unfinished.tar.gz -C $S/runs/harness flash9b_unfinished && log "home unfinished $(du -h $H/flash9b_unfinished.tar.gz | cut -f1)"
log "done"
