#!/bin/bash
# Flash 9B set, after the run (12-04): row supply of the new episodes (rows.py rule, uncapped, 9B tokenizer) beside the
# 200 v4 Flash episodes; the truncated and unfinished copies made at the 11:05 credit stop are superseded (those
# episodes resumed and finished in flash9b): removed from Drive (Drive trash keeps them) and scratch.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
PY=$S/envs/harness/bin/python
O=$S/runs/harness/flash9b
H=$HOME/dopt/runs/flash9b
RC=$HOME/bin/rclone
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp HF_HOME=$S/hf/home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd /trace/home/wxu2/dopt/repo/harness
log() { echo "=== $(date '+%F %T') $*"; }
log "partials left in flash9b: $(ls $O/teacher_dsv41f/*.partial 2>/dev/null | wc -l)"
TOK=$(ls -d $S/hf/home/hub/models--Qwen--Qwen3.5-9B/snapshots/*/ | head -1)
$PY -m dopt.flash_balance supply --episodes $O --tokenizer $TOK --base $H/balance_v4.json --out $H/supply_flash9b.json --workers 32 > $H/logs/supply.log 2>&1
log "supply exit $?"
cp $H/supply_flash9b.json $O/
~/bin/gbk.sh $O trace/scratch/dopt/runs/harness/flash9b keep > $H/logs/gbk_post.log 2>&1
log "drive: $(tail -1 $H/logs/gbk_post.log)"
for d in flash9b_truncated flash9b_unfinished; do
  $RC purge gdrive:dopt_backup/trace/scratch/dopt/runs/harness/$d --contimeout 20s --timeout 300s && log "drive $d removed (trash)"
  rm -rf $S/runs/harness/$d $H/$d.tar.gz && log "scratch/home $d removed"
done
log "done"
