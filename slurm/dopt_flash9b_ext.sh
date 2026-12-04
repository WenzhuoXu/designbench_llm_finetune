#!/bin/bash
# EXTENSION (12-04): after the first plan, tier E full episodes (dopt.flash_balance extend) while the credit lasts;
# same ledger and cap, so a run that already reached the cap admits nothing new and only re-verifies.
# Flash teacher set for the Qwen3.5-9B line (owner order 12-04 10:05 via the coordinator): the remaining OpenRouter
# credit (at most $57.00 more than the $42.44 read at 09:44, so the key's own usage stops at $99.44) on Flash
# episodes on v4 TRAIN problems, mixed to fill the thin cells (dopt/flash_balance.py: A repair phase, B headroom
# starts, C one new full episode per other problem, D filler). Same teacher and settings as the 200 v4 Flash
# episodes: deepseek-v4.1-flash-1017 on deepinfra/fp8, effort T1/T2 high T3/T4 low, temperature 1 top_p 1,
# think 8000, answer 1024, max_tokens 32768, k 3, B 40, max_model_len 65536 (their header value); a prompt that no
# longer fits at k=0 ends the episode (kept) instead of failing it.
# Admission: an episode starts only while spend + projected cost of the running ones fits the cap, so the credit
# buys finished episodes. Episodes on scratch, relayed to Drive every 20 min; plan, ledger, logs, manifest and
# a final archive in ~/dopt/runs/flash9b. Resumable: resubmit and finished episodes are skipped.
#   sbatch ... slurm/dopt_flash9b_run.sh        (CAP=56.0 KEY_STOP=99.0 WORKERS=96)
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
PY=$S/envs/harness/bin/python
TOK=$S/hf/Qwen3.8-27B-tok
V4=$S/data/families/v4
O=$S/runs/harness/flash9b
H=$HOME/dopt/runs/flash9b
CAP=${CAP:-56.0}
KEY_STOP=${KEY_STOP:-99.0}
WORKERS=${WORKERS:-96}
EFFORT="T1=high,T2=high,T3=low,T4=low"
RC=${RCLONE:-$HOME/bin/rclone}
DREL=trace/scratch/dopt/runs/harness/flash9b
export CONDA_PKGS_DIRS=$S/cache/conda_pkgs PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg HF_HOME=$S/hf/home
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd /trace/home/wxu2/dopt/repo/harness
mkdir -p $O $H/logs $TMPDIR
log() { echo "=== $(date '+%F %T') $*"; }
PROBS=$V4/T1/train.jsonl,$V4/T2/train.jsonl,$V4/T3/train.jsonl,$V4/T4/train.jsonl
[ -f $H/plan.tsv ] || $PY -m dopt.flash_balance plan --families $V4 --out $H/plan.tsv
[ -f $H/plan_all.tsv ] || $PY -m dopt.flash_balance extend --plan $H/plan.tsv --families $V4 --rounds 4 --out $H/plan_all.tsv
log "plan: $(grep -vc "^#" $H/plan_all.tsv) episodes; ledger so far \$$($PY -c "from dopt.pilot import ledger_total; print(round(ledger_total('$H/cost_ledger.tsv'), 4))")"

relay() {      # finished episodes (*.jsonl; never .partial or .tmp) to Drive, every 20 min
  while true; do
    sleep 1200
    $RC copy $O gdrive:dopt_backup/$DREL --include '*.jsonl' --contimeout 20s --timeout 300s >> $H/logs/relay.log 2>&1 \
      && echo "$(date '+%F %T') relayed $(find $O -name '*.jsonl' | wc -l)" >> $H/logs/relay.log
    cp $H/cost_ledger.tsv $H/logs/teacher.log $O/ 2>/dev/null
  done
}
relay & RP=$!

$PY -m dopt.pilot teacher --problems $PROBS --plan $H/plan_all.tsv --out $O --effort "$EFFORT" --think-budget 8000 \
    --k-recent 3 --max-model-len 65536 --overflow-ends --workers $WORKERS --cap $CAP --key-stop $KEY_STOP \
    --admission --ledger $H/cost_ledger.tsv --tokenizer $TOK >> $H/logs/teacher.log 2>&1
log "teacher exit $? ($(tail -1 $H/logs/teacher.log | cut -c1-300))"
kill $RP 2>/dev/null

$PY -m dopt.cli verify --episodes $O --problems $PROBS --workers 24 --out $H/verify.json > $H/logs/verify.log 2>&1
log "verify: $(tail -1 $H/logs/verify.log)"
$PY -m dopt.flash_balance manifest --episodes $O --plan $H/plan_all.tsv --verify $H/verify.json --out $H/manifest
log "manifest: $(head -3 $H/manifest.md | tail -1)"
cp $H/manifest.* $H/verify.json $H/plan.tsv $H/plan_all.tsv $H/cost_ledger.tsv $H/logs/teacher.log $O/
~/bin/gbk.sh $O $DREL keep > $H/logs/gbk.log 2>&1
log "drive: $(tail -2 $H/logs/gbk.log | tr '\n' ' ')"
tar czf $H/flash9b_episodes.tar.gz -C $S/runs/harness flash9b && log "home archive $(du -h $H/flash9b_episodes.tar.gz | cut -f1)"
~/bin/gbk.sh $H/flash9b_episodes.tar.gz trace/home/dopt/runs/flash9b/flash9b_episodes.tar.gz keep >> $H/logs/gbk.log 2>&1
log "done"
