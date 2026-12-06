#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 14:00:00
#SBATCH -J dopt9b_handover
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/runs/v4_train_sft9b/logs/handover_%j.out
# Trace side of the 9B train-pool hand-over to the Orchard H100s (chain stage 45; coordinator 12-06 11:00).
# v2 (12-06 ~11:40, replaces job 779870 = handover_trace.sh): two A40 slice jobs, $SLICEJOBS (comma list: shards/
# problems_8.jsonl, then problems_9.jsonl after it), and STATUS_a40 over both slices.
# Watches gdrive:dopt_backup/$DRC_REL/HANDOVER (the coordinator's trigger; drc's controller watches the same file) and
# drc's DONE; writes gdrive:dopt_backup/$DRC_REL/STATUS_a40 (the A40 slices' progress) every 10 min.
#  - drc DONE first: drc finished its problems, no hand-over; exit 0 (the final job 779753 waits for DONE and the slices).
#  - HANDOVER: the A40 slice jobs are cancelled (decisions are checkpointed; partials snapshotted before and
#    after, longest readable copy kept); trace's episodes (shard 0 + the slices, finished and partial) are copied to
#    gdrive:dopt_backup/$HO/episodes/<method> and the partials moved to episodes_handed/; $HO/TRACE_READY is written
#    (drc_ctl.sh then writes $HO/HANDOVER_READY). The pool build is re-pointed at stage 45's output: $OLD (waiting for
#    drc's DONE) are cancelled; once $OREL/DONE and all 200 episode files are on Drive, the same scripts are submitted
#    again with DRC_REL=$OREL: trainpool_9b_trace_final.sh (fetches $OREL/episodes = all 200, verify, score, pool
#    build), then train_readings_trace.sh TAG=all.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
C=$S/code/b1_9b
PY=$S/envs/harness/bin/python
OUT=$S/runs/v4_train_sft9b
METHOD=cs3_qwen35_9b_merged
EPD=$OUT/episodes/$METHOD
SLP=$OUT/shards/problems_a40.jsonl
RC=${RCLONE:-$HOME/bin/rclone}
DRC_REL=drc/storage/dopt9b_tp/run
HO=drc/storage/dopt9b_tp/handover
OREL=${OREL:-orchard/project/dopt_b1_9b/trainpool}
SLICEJOBS=${SLICEJOBS:?}
OLD=${OLD:-"779752 779753 779813"}
RCO="--contimeout 30s --timeout 300s --retries 5"
log() { echo "=== $(date '+%F %T') [handover] $*" | tee -a $OUT/LOG.txt; }
on() { $RC lsf gdrive:dopt_backup/$1 --contimeout 30s --timeout 120s >/dev/null 2>&1; }
ndec() { $PY -c "
import json, sys
n = 0
try:
    for l in open(sys.argv[1]):
        n += json.loads(l).get('type') == 'decision'
except Exception:
    n = -1
print(n)" $1; }
status() {
  local line
  line=$($PY -c "
import json, os, sys, time
d, P, st = sys.argv[1], sys.argv[2], sys.argv[3]
ids = [json.loads(l)['problem_id'] for l in open(P) if l.strip()]
fin = op = dec = 0
left = []
for i in ids:
    for suf, kind in (('__s0.jsonl', 'f'), ('__s0.jsonl.partial', 'p')):
        p = os.path.join(d, i + suf)
        if os.path.exists(p):
            n = sum(1 for l in open(p, errors='replace') if '\"type\": \"decision\"' in l)
            dec += n
            if kind == 'f':
                fin += 1
            else:
                op += 1; left.append(max(0, 40 - n))
            break
    else:
        left.append(40)
now = time.time()
open(st, 'a').write('%d %d\n' % (now, dec))
pts = [tuple(map(float, l.split())) for l in open(st) if l.strip()]
old = [p for p in pts if p[0] >= now - 1800]
rate = (dec - old[0][1]) / ((now - old[0][0]) / 60) if old and now - old[0][0] > 300 else float('nan')
rem = sum(left)
print('A40 slice: %d of %d finished, %d open, %d not started; ~%d decisions left, the least advanced episode needs ~%d more; last 30 min %.1f decisions/min -> ~%.0f min of work at that rate'
      % (fin, len(ids), op, len(ids) - fin - op, rem, max(left or [0]), rate, rem / rate if rate == rate and rate > 0 else float('nan')))
" $EPD $SLP $OUT/state/rate_a40.txt)
  echo "$(date '+%F %T') $line" | tee $OUT/STATUS_a40 | $RC rcat gdrive:dopt_backup/$DRC_REL/STATUS_a40 --contimeout 30s --timeout 120s 2>/dev/null
}

cat $OUT/shards/problems_8.jsonl $OUT/shards/problems_9.jsonl > $SLP || { log "ABORT: slice problem files missing"; exit 2; }
log "watching gdrive:dopt_backup/$DRC_REL/HANDOVER and DONE (A40 slice jobs $SLICEJOBS, $(wc -l < $SLP) problems)"
k=0
while :; do
  on $DRC_REL/DONE && { log "drc DONE on Drive: no hand-over"; exit 0; }
  on $DRC_REL/HANDOVER && break
  [ $((k % 10)) = 0 ] && status
  k=$((k + 1)); sleep 60
done

log "HANDOVER on Drive: handing trace's episodes to the H100s"
rm -rf $OUT/snap_ho; mkdir -p $OUT/snap_ho/a $OUT/snap_ho/b
cp -p $EPD/*.partial $OUT/snap_ho/a/ 2>/dev/null
scancel ${SLICEJOBS//,/ }
for i in $(seq 60); do squeue -h -j $SLICEJOBS 2>/dev/null | grep -q . || break; sleep 5; done
squeue -h -j $SLICEJOBS 2>/dev/null | grep -q . && { log "ABORT: slice jobs $SLICEJOBS still in the queue 5 min after scancel"; exit 2; }
cp -p $EPD/*.partial $OUT/snap_ho/b/ 2>/dev/null
fix=0
for f in $EPD/*.partial; do
  [ -e "$f" ] || continue
  b=$(basename $f); cur=$(ndec $f); best=$cur; src=""
  for s in b a; do [ -f $OUT/snap_ho/$s/$b ] || continue; n=$(ndec $OUT/snap_ho/$s/$b); [ "$n" -gt "$best" ] && { best=$n; src=$s; }; done
  [ -n "$src" ] && { cp -p $OUT/snap_ho/$src/$b $f; fix=$((fix + 1)); log "restored $b from snapshot $src ($cur -> $best decisions)"; }
  [ "$best" -ge 0 ] || log "WARN: $b unreadable in every copy"
done
read FIN FAIL PART < <($PY -I $C/colab/count_finished.py $EPD)
$RC copy $EPD gdrive:dopt_backup/$HO/episodes/$METHOD --include '*.jsonl' --include '*.partial' $RCO >> $OUT/logs/relay.log 2>&1 \
  || { log "ABORT: copy of trace's episodes to gdrive:dopt_backup/$HO failed"; exit 3; }
mkdir -p $OUT/episodes_handed; mv $EPD/*.partial $OUT/episodes_handed/ 2>/dev/null
echo "$(date '+%F %T') trace: $FIN finished, $FAIL failed, $PART partial (shard 0 + A40 slice; $fix partials restored from snapshots)" \
  | $RC rcat gdrive:dopt_backup/$HO/TRACE_READY $RCO && log "trace episodes on gdrive:dopt_backup/$HO/episodes/$METHOD ($FIN finished, $PART partial); TRACE_READY written"

scancel $OLD; sleep 10
log "cancelled $OLD; waiting for stage 45: gdrive:dopt_backup/$OREL/DONE and 200 episode files in $OREL/episodes/$METHOD (stable over 2 polls)"
# stage 45 touches DONE before its relay, so DONE alone can precede the episode files: wait for all 200 files as well
prev=-1
while :; do
  if on $OREL/DONE; then
    n=$($RC lsf gdrive:dopt_backup/$OREL/episodes/$METHOD --include '*.jsonl' --contimeout 30s --timeout 120s 2>/dev/null | wc -l)
    [ "$n" -ge 200 ] && [ "$n" = "$prev" ] && break
    prev=$n
  fi
  sleep 120
done
cd $C/scripts
F2=$(sbatch --parsable --qos=normal --export=ALL,DRC_REL=$OREL,DRC_WAIT_MIN=0 trainpool_9b_trace_final.sh)
R2=$(sbatch --parsable --qos=normal --dependency=afterok:$F2 --export=ALL,TAG=all train_readings_trace.sh)
log "stage 45's 200 episodes on gdrive:dopt_backup/$OREL: final $F2 (fetch, verify, score, pool build) -> readings TAG=all $R2"
echo "$(date '+%F %T') cancelled $OLD; final $F2 (episodes from $OREL) -> readings $R2" | $RC rcat gdrive:dopt_backup/$HO/TRACE_JOBS $RCO
