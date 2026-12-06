#!/bin/bash
# 9B RL start = the very weights that generate the train pool (coordinator 12-06 04:00: "the RL must start from weights
# whose sha1s match the ones that generated the pool"). The pool is generated on trace A40s from the trace merge of
# run3/final ($S/b1/merged_run3, trace job 779633); Orchard's own merge 182240 is queued in preempt (est. 12-07 22:01).
# Waits for gdrive:dopt_backup/trace/scratch/dopt/b1/merged_run3.SHA1SUMS (relayed by trace job 779648 after the upload),
# fetches the dir to $R9/merged_run3.fetch, checks every sha1 against it, then renames it to $R9/merged_run3 (the MODEL
# of SWITCH.env block A and the b1_stage_9b.sh default) with merged_run3.SHA1SUMS beside it. 182240 then finds
# merged_run3/MERGE.json and exits without merging. If Orchard's own merge is already there, nothing is replaced:
# the two SHA1SUMS are compared and the result logged.
set -uo pipefail
R9=/project/community/wxu2/dopt_b1_9b
D=gdrive:dopt_backup/trace/scratch/dopt/b1
RC=${RCLONE:-rclone}
WAIT_MIN=${WAIT_MIN:-420}
L=$R9/logs/fetch_merged_trace.log
log() { echo "=== $(date '+%F %T') $*" | tee -a $L; }
mkdir -p $R9/logs
waited=0
until $RC copyto $D/merged_run3.SHA1SUMS $R9/merged_run3.trace.SHA1SUMS --contimeout 30s --timeout 120s 2>/dev/null \
      && [ -s $R9/merged_run3.trace.SHA1SUMS ]; do
  [ $waited -ge $WAIT_MIN ] && { log "ABORT: $D/merged_run3.SHA1SUMS missing after $waited min"; exit 2; }
  sleep 300; waited=$((waited + 5))
done
log "trace SHA1SUMS on Drive (sha1 $(sha1sum < $R9/merged_run3.trace.SHA1SUMS | cut -c1-12), $(wc -l < $R9/merged_run3.trace.SHA1SUMS) files; waited $waited min)"
if [ -s $R9/merged_run3/MERGE.json ]; then
  if [ -s $R9/merged_run3.SHA1SUMS ] && cmp -s $R9/merged_run3.SHA1SUMS $R9/merged_run3.trace.SHA1SUMS; then
    log "Orchard merged_run3 exists and its SHA1SUMS equal trace's: nothing to do"
  else
    log "Orchard merged_run3 exists and DIFFERS from trace's: $(diff $R9/merged_run3.SHA1SUMS $R9/merged_run3.trace.SHA1SUMS | grep -c '^<') files differ; not replaced"
  fi
  exit 0
fi
F=$R9/merged_run3.fetch
mkdir -p $F
nice -n 10 $RC copy $D/merged_run3 $F --transfers 4 --contimeout 30s --timeout 600s --retries 5 >> $L 2>&1 \
  || { log "ABORT: fetch failed"; exit 3; }
(cd $F && sha1sum -c --quiet $R9/merged_run3.trace.SHA1SUMS) >> $L 2>&1 || { log "ABORT: sha1 check of $F failed"; exit 4; }
[ -s $R9/merged_run3/MERGE.json ] && { log "Orchard merge appeared meanwhile; $F kept beside it, nothing replaced"; exit 0; }
rm -rf $R9/merged_run3
mv $F $R9/merged_run3 && cp $R9/merged_run3.trace.SHA1SUMS $R9/merged_run3.SHA1SUMS
echo "trace merge of run3/final (trace job 779633, merge_sft_adapter.py), fetched $(date '+%F %T'); = the weights that generated pool_v1_9b" > $R9/merged_run3.SOURCE
log "merged_run3 = trace merge ($(du -sh $R9/merged_run3 | cut -f1); adapter_sha1 $(python3 -c "import json; print(json.load(open('$R9/merged_run3/MERGE.json'))['adapter_sha1'])"))"
