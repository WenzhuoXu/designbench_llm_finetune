#!/bin/bash
# A3 report, paired against base as Orchard stage 15 lands (coordinator 12-03): every CHECK_MIN minutes
# (default 15) counts the base episodes of the 9 batch1 problems in the trace sync directory
# (runs/v4_train_base/episodes/base_qwen38, filled by dopt_v4_train_sync_trace.sh); whenever the count grows,
# reruns dopt.teacher_gpt report and copies report/ to Drive. Ends when all 9 are in, or after HOURS (8).
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
PY=$S/envs/harness/bin/python
O=$S/runs/harness/v4/teacher_gpt
BASE=$S/runs/v4_train_base/episodes/base_qwen38
IDS="T1_ldo_folded_cascode_0086 T1_Ramos_PFC_Pin_3_0087 T1_Leung_NMCNR_Pin_3_0182 T3_cantilever_0199 T3_bridge_0257 T3_tower_0015 T4_board_0050 T4_board_0039 T4_board_0035"
RC=${RCLONE:-$HOME/bin/rclone}
export TMPDIR=$S/tmp XDG_CACHE_HOME=$S/cache/xdg
cd /trace/home/wxu2/dopt/repo/harness
log() { echo "=== $(date '+%F %T') $*"; }
END=$(( $(date +%s) + ${HOURS:-8} * 3600 ))
last=-1
while [ $(date +%s) -lt $END ]; do
  n=0; have=""
  for i in $IDS; do
    if ls $BASE/${i}__*s0.jsonl > /dev/null 2>&1; then n=$((n + 1)); have="$have $i"; fi
  done
  if [ $n -gt $last ]; then
    $PY -m dopt.teacher_gpt report --runs $O --base-eps $BASE --out $O/report > $O/logs/report.log 2>&1
    $RC copy $O/report gdrive:dopt_backup/trace/scratch/dopt/runs/harness/v4/teacher_gpt/report \
        --contimeout 20s --timeout 300s > /dev/null 2>&1 && d=drive-ok || d=drive-failed
    log "base on the 9 batch1 problems: $n ($have ); report rerun, $d"
    last=$n
  fi
  [ $n -ge 9 ] && { log "all 9 in"; break; }
  sleep $(( ${CHECK_MIN:-15} * 60 ))
done
log "done"
