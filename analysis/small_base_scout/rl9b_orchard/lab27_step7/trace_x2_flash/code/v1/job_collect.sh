#!/bin/bash
# T1pub batch beyond order 7236, stronger-model units through OpenRouter (fx_collect.py): waits for the go file ($W/GO_BATCH,
# one line: the effort level chosen by the pilot, written after the dry check was read) and for the state list + pool3 on
# Drive (gdrive:dopt_backup/lab27/x2, written by drc's t1c_chain5b.sh), checks them against MD5SUMS_t1c5, then runs the
# collector over the whole list under the task's cap. Units go to $W/run/{C,done}; relayed to gdrive:dopt_backup/lab27/
# x2_flash/{C,done} every 20 min and at the end (gbk.sh, md5-checked). Resumable: resubmit and finished units are skipped,
# checkpointed units resume. STOP: $W/run/STOP.
set -uo pipefail
source /trace/scratch/biosimmlab/wxu2/dopt/flash_x2/v1/fx_env.sh
CONC=${CONC:-64}; SLOTS=${SLOTS:-32}; WAIT_MAX=${WAIT_MAX:-18000}
X=$W/x2; R=$W/run; J=${SLURM_JOB_ID:-nojob}; mkdir -p $X $R
log() { echo "=== $(date '+%F %T') [fx collect $J] $*" | tee -a $W/LOG.txt; }
cd $H
T0=$(date +%s); log "start on $(hostname), $(nproc) cores; waiting for $W/GO_BATCH and the list on Drive"
while :; do
  if [ -s $W/GO_BATCH ]; then
    $RC copy $D/x2 $X --transfers 8 -q 2>> $W/logs/x2_pull.log
    if [ -s $X/states_x2.jsonl ] && [ -s $X/MD5SUMS_t1c5 ] && [ -s $X/pool3/pool.jsonl ] \
       && (cd $X && grep -E '  (states_x2\.jsonl|pool3/pool\.jsonl)$' MD5SUMS_t1c5 | md5sum -c --quiet) >> $W/logs/x2_pull.log 2>&1 \
       && $PY -c "
import json, os, sys
X = sys.argv[1]
S = [json.loads(l) for l in open(X + '/states_x2.jsonl') if l.strip()]
miss = sorted({e['log'] for e in S if not os.path.exists(os.path.join(X, 'pool3', e['log']))})
print(len(S), 'states;', len({e['log'] for e in S}), 'episode logs;', len(miss), 'missing', miss[:3])
sys.exit(1 if miss or not S else 0)" $X >> $W/logs/x2_pull.log 2>&1 \
       && $RC check $D/x2 $X --one-way -q >> $W/logs/x2_pull.log 2>&1; then
      break
    fi
  fi
  [ $(( $(date +%s) - T0 )) -lt $WAIT_MAX ] || { log "ABORT: no go file or no complete list on Drive after $WAIT_MAX s ($(tail -1 $W/logs/x2_pull.log 2>/dev/null | cut -c1-200))"; exit 3; }
  sleep 300
done
EFF=$(head -1 $W/GO_BATCH | tr -d ' \r\n')
N=$(wc -l < $X/states_x2.jsonl)
log "list: $N states (orders $(head -1 $X/states_x2.jsonl | grep -o '\"order\": [0-9]*' | cut -d' ' -f2)-$(tail -1 $X/states_x2.jsonl | grep -o '\"order\": [0-9]*' | cut -d' ' -f2), md5 $(md5sum < $X/states_x2.jsonl | cut -c1-8)); effort $EFF; conc $CONC, solve slots $SLOTS; cap $CAP USD over key usage $USAGE0"
relay() {
  while true; do
    sleep 1200
    $RC copy $R/C $D/x2_flash/C --transfers 8 -q; $RC copy $R/done $D/x2_flash/done --transfers 8 -q
    $RC copyto $LEDGER $D/x2_flash/ledger.tsv -q
    echo "$(date '+%F %T') relayed C=$(ls $R/C 2>/dev/null | wc -l) done=$(ls $R/done 2>/dev/null | wc -l)" >> $W/logs/relay.log
  done
}
relay & RP=$!
trap 'log "TERM: stopping (checkpointed units resume on the next run)"; kill $RP 2>/dev/null; pkill -TERM -P $$ 2>/dev/null; exit 75' TERM INT USR1
for PASS in 1 2 3; do
  [ -e $R/STOP ] && break
  $PY $V/fx_collect.py --states $X/states_x2.jsonl --pool $X/pool3 --out $R --tokenizer $M9 --ledger $LEDGER \
    --usage0 $USAGE0 --cap $CAP --effort $EFF --conc $CONC --solve-slots $SLOTS >> $W/logs/collect_$J.log 2>&1 &
  CP=$!; wait $CP; rc=$?
  last=$(tail -1 $W/logs/collect_$J.log | cut -c1-600)
  log "pass $PASS rc=$rc: $last"
  echo "$last" | grep -q '"units_left": 0' && break
  echo "$last" | grep -qE '"cap_closed": true|"halt": "' && break
done
kill $RP 2>/dev/null
$RC copyto $LEDGER $D/x2_flash/ledger.tsv -q
~/bin/gbk.sh $R/C lab27/x2_flash/C keep > $W/logs/gbk_C_$J.log 2>&1; ~/bin/gbk.sh $R/done lab27/x2_flash/done keep > $W/logs/gbk_done_$J.log 2>&1
log "end: $(ls $R/C | wc -l) units in run/C of $((2 * N)); ledger $(awk -F'\t' '{n++; c+=$11; i+=$7; o+=$8} END {printf "%d calls, %.4f USD, %d tokens in, %d out", n, c, i, o}' $LEDGER); Drive: $(tail -1 $W/logs/gbk_C_$J.log | cut -c1-160)"
