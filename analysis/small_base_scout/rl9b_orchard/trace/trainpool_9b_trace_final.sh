#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 64
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -J dopt9b_tp_final
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/runs/v4_train_sft9b/logs/final_%j.out
# After the A40 shards (afterany): the drc episodes (shards 2-7, trainpool_9b_drc.sh on drc GPU 4) are fetched from
# gdrive:dopt_backup/$DRC_REL once its DONE marker is there; then verify + score the 200 train-pool episodes on trace
# numerics (as trainpool_9b_orchard.sh), relay them to Drive, then the pool build (build_pool_9b_trace.sh, FETCH=0: the
# episodes are in $S/runs/v4_train_sft9b/episodes) -> $S/b1/pool_v1_9b and its Drive copy trace/scratch/dopt/b1/pool_v1_9b,
# the path b1_stage_9b.sh / 50_b1_9b.sh fetch. The pool admits the finished episodes; unfinished ones are reported.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
C=$S/code/b1_9b
H=$C/harness
PY=$S/envs/harness/bin/python
V4=$S/data/families/v4
OUT=$S/runs/v4_train_sft9b
RC=${RCLONE:-$HOME/bin/rclone}
DREL=trace/scratch/dopt/runs/v4_train_sft9b
DRC_REL=${DRC_REL:-drc/storage/dopt9b_tp/run}
DRC_WAIT_MIN=${DRC_WAIT_MIN:-480}
log() { echo "=== $(date '+%F %T') [final] $*" | tee -a $OUT/LOG.txt; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HOME=$S/hf/home
export PYTHONPATH=$H LD_LIBRARY_PATH=$S/envs/harness/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} DOPT_PYTHON=$PY
cd $H
for F in T4 T1 T3 T2; do cat $V4/$F/train.jsonl; done > $OUT/problems_train.jsonl
read FIN FAIL PART < <($PY -I $C/colab/count_finished.py $OUT/episodes/cs3_qwen35_9b_merged)
log "trace shards done: $FIN finished, $FAIL failed, $PART partial; waiting for gdrive:dopt_backup/$DRC_REL/DONE"
waited=0
until $RC lsf gdrive:dopt_backup/$DRC_REL/DONE --contimeout 30s --timeout 120s >/dev/null 2>&1; do
  [ $waited -ge $DRC_WAIT_MIN ] && { log "drc DONE missing after $waited min: building from what is here"; break; }
  sleep 300; waited=$((waited + 5))
done
$RC copy gdrive:dopt_backup/$DRC_REL/episodes $OUT/episodes --exclude '*.partial' --contimeout 30s --timeout 300s --retries 5 \
  >> $OUT/logs/drc_fetch.log 2>&1 && log "drc episodes fetched ($($RC cat gdrive:dopt_backup/$DRC_REL/DONE 2>/dev/null))"
read FIN FAIL PART < <($PY -I $C/colab/count_finished.py $OUT/episodes/cs3_qwen35_9b_merged)
log "all: $FIN finished, $FAIL failed, $PART partial of $(wc -l < $OUT/problems_train.jsonl)"
$PY -m dopt.cli verify --episodes $OUT/episodes --problems $OUT/problems_train.jsonl --workers 48 \
  --out $OUT/verify.json > $OUT/logs/verify.log 2>&1
$PY -m dopt.cli score --episodes $OUT/episodes --out $OUT/score.json >> $OUT/logs/verify.log 2>&1
log "verify: $(head -c 300 $OUT/verify.json | tr -d '\n')"
$RC copy $OUT gdrive:dopt_backup/$DREL --exclude '*.partial' --exclude 'logs/vllm_*' --contimeout 20s --timeout 300s \
  >> $OUT/logs/relay.log 2>&1 && log "episodes, verify, score relayed to gdrive:dopt_backup/$DREL"
FETCH=0 bash $C/scripts/build_pool_9b_trace.sh > $OUT/logs/pool_build.log 2>&1
PRC=$?
log "pool build exit $PRC: $(tail -3 $OUT/logs/pool_build.log | tr '\n' ' ' | cut -c1-500)"
[ $PRC -eq 0 ] || exit 9
log "pool_v1_9b: $(wc -l < $S/b1/pool_v1_9b/pool.jsonl) prefixes; report $S/b1/pool_v1_9b/pool_report.json"
