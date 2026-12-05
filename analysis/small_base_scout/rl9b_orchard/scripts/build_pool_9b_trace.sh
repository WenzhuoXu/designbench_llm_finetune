#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 64
#SBATCH --mem=128G
#SBATCH -t 1-00:00:00
#SBATCH -J dopt_b1_pool9b
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/b1/logs/pool9b_%j.out
# 9B line (prepared 2026-12-05, not run): prefix pool pool_v1_9b for 9B B1 on Orchard, CPU job on trace.
#   sbatch --qos=normal scripts/build_pool_9b_trace.sh     (pass --qos=normal explicitly through the slurm MCP)
# The impl's scripts/build_pool.sh (md5 a115e0d2, unchanged) with this environment:
#   PY         $S/envs/harness/bin/python (as pool_v1; trace numerics are the pinned reference)
#   TOK        the Qwen3.5-9B snapshot c2022362 on trace (tokenizer, template, config)
#   H          $S/code/b1_9b/harness = commit 55159df's dopt, the harness of the 9B episodes (drc repo_meas)
#   IMPL       $S/code/b1_9b/impl = the Orchard dopt_b1/impl copy + 9B overlay (pool.py da6a4803, the trainer's)
#   BASE_RUNS  $S/runs/v4_train_sft9b/episodes: the 200 SFT-9B train episodes from trainpool_9b_orchard.sh, fetched
#              here from Drive (gdrive:dopt_backup/orchard/project/dopt_b1_9b/trainpool/episodes)
#   OUT/DREL   $S/b1/pool_v1_9b, trace/scratch/dopt/b1/pool_v1_9b (b1_stage_9b.sh fetches that Drive path)
#   TEACHER_SOURCES unset: no teacher prefixes (design_v3).
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
C=$S/code/b1_9b
EP=$S/runs/v4_train_sft9b/episodes
SRC=${SRC:-gdrive:dopt_backup/orchard/project/dopt_b1_9b/trainpool/episodes}
RC=${RCLONE:-$HOME/bin/rclone}
log() { echo "=== $(date '+%F %T') $*"; }
mkdir -p $EP $S/b1/logs
if [ "${FETCH:-1}" = 1 ]; then
  $RC copy $SRC $EP --exclude '*.partial' --contimeout 30s --timeout 600s || { log "ABORT: fetch from $SRC failed"; exit 2; }
fi
n=$(ls $EP/*/*.jsonl 2>/dev/null | wc -l)
log "SFT-9B train episodes in $EP: $n ($(ls $EP))"
[ $n -ge 200 ] || log "note: $n of 200 episodes present (build_pool.sh admits what is there)"
[ "$(cat $C/harness/COMMIT 2>/dev/null)" = 55159df ] || { log "ABORT: $C/harness is not commit 55159df"; exit 3; }
export PY=$S/envs/harness/bin/python
export TOK=$S/hf/home/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
export H=$C/harness IMPL=$C/impl BASE_RUNS=$EP OUT=$S/b1/pool_v1_9b DREL=trace/scratch/dopt/b1/pool_v1_9b
unset TEACHER_SOURCES
exec bash $C/impl/scripts/build_pool.sh
