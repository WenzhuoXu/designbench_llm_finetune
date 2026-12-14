#!/bin/bash
# T1pub batch beyond order 7236: score the Flash stronger-model units against the own-model units and build the rows.
# Waits for drc's own-model units of the list (3 per state, gdrive:dopt_backup/lab27/drc_t1c/{C,done}, pushed by drc every
# 30 min) until all are there or DEADLINE (epoch s) passes, then runs step 6/7's chain unchanged apart from the scorer's
# teacher fields: t1c_yield.py prep (09:42 s_P) -> lab27_score_flash.py -> t1c_yield.py yield -> build_rows_t1c.py --p-rule
# held [--other-rows: rows_s7.jsonl from Drive when stage 94 has written it]. Outputs in $W/score_<stamp>, copied to
# gdrive:dopt_backup/lab27/x2_flash/score_<stamp> (gbk.sh).
set -uo pipefail
source /trace/scratch/biosimmlab/wxu2/dopt/flash_x2/v1/fx_env.sh
X=$W/x2; R=$W/run; C3=$W/cs3; J=${SLURM_JOB_ID:-nojob}; mkdir -p $C3/C $C3/done
DEADLINE=${DEADLINE:-$(( $(date +%s) + 36000 ))}
log() { echo "=== $(date '+%F %T') [fx score $J] $*" | tee -a $W/LOG.txt; }
cd $H
N=$(wc -l < $X/states_x2.jsonl)
$PY -c "
import json, sys
S = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
open(sys.argv[2] + '/list_C.txt', 'w').write(''.join('%s__cs3_%d.jsonl\n' % (e['sid'], k) for e in S for k in (1, 2, 3)))
open(sys.argv[2] + '/list_done.txt', 'w').write(''.join('%s__cs3_%d.json\n' % (e['sid'], k) for e in S for k in (1, 2, 3)))" $X/states_x2.jsonl $C3
log "start: $N states, $(ls $R/C | wc -l) Flash units in run/C; waiting for $((3 * N)) own-model units on Drive (deadline $(date -d @$DEADLINE '+%F %T'))"
while :; do
  $RC copy $D/drc_t1c/done $C3/done --files-from $C3/list_done.txt --no-traverse --transfers 8 -q 2>> $W/logs/cs3_pull.log
  $RC copy $D/drc_t1c/C $C3/C --files-from $C3/list_C.txt --no-traverse --transfers 8 -q 2>> $W/logs/cs3_pull.log
  nd=$(ls $C3/done | wc -l); nc=$(ls $C3/C | wc -l)
  echo "$(date '+%F %T') own-model units on Drive: done $nd, C $nc of $((3 * N))" >> $W/logs/cs3_pull.log
  [ $nd -ge $((3 * N)) ] && break
  [ $(date +%s) -lt $DEADLINE ] || { log "deadline: own-model units done $nd, C $nc of $((3 * N)); scoring the complete states"; break; }
  sleep 1200
done
sleep 60; $RC copy $D/drc_t1c/C $C3/C --files-from $C3/list_C.txt --no-traverse --transfers 8 -q 2>> $W/logs/cs3_pull.log
SC=$W/score_$(date +%m%d_%H%M); mkdir -p $SC
log "own-model units: done $(ls $C3/done | wc -l), C $(ls $C3/C | wc -l) of $((3 * N)); scoring into $SC"
OTHER=""
if $RC copyto gdrive:dopt_backup/orchard/home/lab27s7/rows/rows_s7.jsonl $W/other/rows_s7.jsonl -q 2>> $W/logs/cs3_pull.log && [ -s $W/other/rows_s7.jsonl ]; then
  OTHER="--other-rows $W/other/rows_s7.jsonl"; log "R5 reference: rows_s7.jsonl from Drive ($(wc -l < $W/other/rows_s7.jsonl) rows, sha1 $(sha1sum < $W/other/rows_s7.jsonl | cut -c1-12))"
else
  log "R5 reference: rows_s7.jsonl is not on Drive; R5 runs within the batch only"
fi
$PY $W/t1c_yield.py prep $X/states_x2.jsonl $TRAIN0942 0 $SC/states_score.jsonl > $SC/prep.out || { log "ABORT: prep"; exit 2; }
$PY $V/lab27_score_flash.py --states $SC/states_score.jsonl --pool $X/pool3 --runs $R,$C3 --tokenizer $M9 --out $SC \
  --workers ${SLURM_CPUS_PER_TASK:-8} > $SC/score.log 2>&1 || { log "ABORT: lab27_score_flash.py ($(tail -2 $SC/score.log | tr '\n' ' ' | cut -c1-300))"; exit 3; }
$PY $W/t1c_yield.py yield $SC/states_score.jsonl $SC/states_scored.jsonl > $SC/yield.md
PYTHONPATH=$H:$W $PY $W/build_rows_t1c.py --score $SC --states $SC/states_score.jsonl --out $SC/t1c --tokenizer $M9 $OTHER \
  --p-rule held > $SC/build_rows.log 2>&1 || { log "ABORT: build_rows_t1c.py ($(tail -2 $SC/build_rows.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
$PY $V/fx_summary.py $W $SC > $SC/summary_x2_flash.md 2> $SC/summary_x2_flash.err || log "summary failed ($(tail -1 $SC/summary_x2_flash.err | cut -c1-200))"
(cd $SC && sha1sum t1c/rows_t1c.jsonl states_scored.jsonl continuations.jsonl rows_g27_win.jsonl t1c/drops.jsonl > SHA1SUMS)
md5sum $V/lab27_score_flash.py $W/lab27_reward.py $W/t1c_yield.py $W/build_rows_t1c.py $V/fx_collect.py $TRAIN0942 $X/states_x2.jsonl > $SC/MD5SUMS_code
~/bin/gbk.sh $SC lab27/x2_flash/$(basename $SC) keep > $W/logs/gbk_score_$J.log 2>&1
log "end: $(wc -l < $SC/states_scored.jsonl) states scored; $(tail -1 $SC/yield.md); rows $(wc -l < $SC/t1c/rows_t1c.jsonl) (sha1 $(sha1sum < $SC/t1c/rows_t1c.jsonl | cut -c1-40)); Drive: $(tail -1 $W/logs/gbk_score_$J.log | cut -c1-160)"
