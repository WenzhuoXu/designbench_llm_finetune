#!/bin/bash
# Rows handoff, trace side (coordinator 12-03). Waits until the v4 runner has built its final rows (its log
# shows "teacher spend (this run)", printed after the top-up rebuild), or until the runner job has ended
# with a rows file present. Then: sha1 of the rows and the report, a row report (supply, short_by, length
# quantiles per family) in the run directory, Drive relay of the rows directory, and a ROWS_READY marker
# that the Orchard helper (dopt_v4_orchard_rows.sh) waits for.
#   bash slurm/dopt_v4_rows_relay.sh RUNNER_LOG RUNNER_SLURM_ID
set -uo pipefail
LOGF=${1:?runner log}; JID=${2:?runner slurm id}
S=/trace/scratch/biosimmlab/wxu2/dopt
R=$S/runs/harness/v4
PY=$S/envs/harness/bin/python
REL=trace/scratch/dopt/runs/harness/v4/rows
RC=${RCLONE:-$HOME/bin/rclone}
log() { echo "=== $(date '+%F %T') $*"; }
END=$(( $(date +%s) + ${HOURS:-14} * 3600 ))
while :; do
  grep -q 'teacher spend (this run)' $LOGF 2>/dev/null && break
  if ! squeue -j $JID -h 2>/dev/null | grep -q . && [ -s $R/rows/rows_v4.jsonl ]; then log "runner $JID ended; rows present"; break; fi
  [ $(date +%s) -ge $END ] && { log "ABORT: no final rows within the time limit"; exit 2; }
  sleep 120
done
[ -s $R/rows/rows_v4.jsonl ] || { log "ABORT: $R/rows/rows_v4.jsonl missing"; exit 3; }
log "final rows: $(wc -l < $R/rows/rows_v4.jsonl) lines"
(cd $R/rows && sha1sum rows_v4.jsonl rows_v4.jsonl.report.json > rows.sha1 && cat rows.sha1)
$PY - $R/rows/rows_v4.jsonl.report.json $R/rows_report.md <<'EOF'
import json, sys
rep = json.load(open(sys.argv[1]))
b, sl = rep["balance"], rep.get("supply_lengths", {})
L = ["# v4 cold-start rows (format v2 + A-E; pilot1 excluded; heldout problems and groups excluded)", "",
     "max_model_len %s (teacher k-fitting, measurement and SFT)" % rep.get("max_model_len"), "",
     "| family | supply (repair / improve) | taken | quota | short_by | taken repair / improve | first / top-up | groups | prompt p50 / p90 / max | completion p50 / p90 / max | longest row | rows > 65,536 |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
tot = over = 0
for f, v in sorted(b.items()):
    ln = v.get("lengths", {}); p, c = ln.get("prompt", {}), ln.get("completion", {})
    ph, fv = v.get("phase", {}), v.get("first_vs_topup", {})
    tot += v["taken"]
    L.append("| %s | %s (%s / %s) | %s | %s | %s | %s / %s | %s / %s | %s | %s / %s / %s | %s / %s / %s | %s | %s |" % (
        f, v["supply"], v.get("supply_repair"), v.get("supply_improve"), v["taken"], v["quota"], v.get("short_by"),
        ph.get("repair", 0), ph.get("improve", 0), fv.get("first", 0), fv.get("topup", 0), v.get("groups"),
        p.get("p50"), p.get("p90"), p.get("max"), c.get("p50"), c.get("p90"), c.get("max"),
        ln.get("total_max"), ln.get("n_total_over_65536")))
    over += ln.get("n_total_over_65536") or 0
L += ["", "total rows: %d; taken rows over 65,536 tokens (prompt + completion): %d" % (tot, over),
      "", "Supply length quantiles (all eligible rows before selection):", ""]
for f, v in sorted(sl.items()):
    L.append("- %s: prompt p50/p90/max %s/%s/%s, completion %s/%s/%s, longest row %s, rows > 65,536: %s" % (
        f, v["prompt"]["p50"], v["prompt"]["p90"], v["prompt"]["max"], v["completion"]["p50"], v["completion"]["p90"], v["completion"]["max"],
        v.get("total_max"), v.get("n_total_over_65536")))
sk = [e for e in rep.get("episodes", []) if e.get("skipped")]
L += ["", "episodes skipped: %d (%s)" % (len(sk), sorted({e["skipped"][:60] for e in sk}))]
open(sys.argv[2], "w").write("\n".join(L) + "\n")
print("\n".join(L))
EOF
cp $R/rows_report.md $R/rows/rows_report.md
~/bin/gbk.sh $R/rows $REL keep || { log "ABORT: Drive relay failed"; exit 4; }
date -Is > $R/rows/ROWS_READY
$RC copyto $R/rows/ROWS_READY gdrive:dopt_backup/$REL/ROWS_READY && log "ROWS_READY written to gdrive:dopt_backup/$REL"
