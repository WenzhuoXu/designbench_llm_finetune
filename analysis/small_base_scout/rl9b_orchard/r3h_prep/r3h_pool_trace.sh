#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -J dopt_r3hpool
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/b1/logs/r3hpool_%j.out
# r3h pool (coordinator 12-07 15:25 item 1, 16:50): pool_r3h_9b = pool_r3_9b (sha1 f886c1c6) without the 11 add-on T2
# problems within one thickness point of a held-out NACA code. Kept lines byte-identical, family_units.json and every
# s_P unchanged. pool_r3_9b stays as built. Drive copy gdrive:dopt_backup/trace/scratch/dopt/b1/pool_r3h_9b (gbk.sh keep).
# Exit codes: 0 done, 2 output exists / inputs missing, 4 filter failed, 5 relay failed.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
R3=$S/b1/pool_r3_9b
V1=$S/b1/pool_v1_9b
VET=$S/b1/r3add/vet_r3add.json
D=$S/b1/r3h
OUT=$S/b1/pool_r3h_9b
DREL=trace/scratch/dopt/b1/pool_r3h_9b
PY=$S/envs/harness/bin/python
log() { echo "=== $(date '+%F %T') $*"; }
[ -e $OUT ] && { log "ABORT: $OUT exists"; exit 2; }
[ "$(sha1sum $R3/pool.jsonl | cut -c1-40)" = f886c1c6f67c6b1daaf3908018d4a8794ea7df94 ] || { log "ABORT: pool_r3_9b sha1"; exit 2; }
for f in $V1/pool.jsonl $VET $D/drop_pool_r3h.py; do [ -s $f ] || { log "ABORT: $f missing"; exit 2; }; done
rm -rf $OUT.tmp && mkdir -p $OUT.tmp/episodes
$PY $D/drop_pool_r3h.py $R3 $V1 $OUT.tmp $VET > $D/drop.log 2>&1 || { log "ABORT: filter failed ($(tail -3 $D/drop.log | tr '\n' ' '))"; exit 4; }
cp -al $R3/episodes/. $OUT.tmp/episodes/ || { log "ABORT: episodes link failed"; exit 4; }
while read -r l; do rm -f "$OUT.tmp/$l"; done < $OUT.tmp/dropped_logs.txt
# every kept entry's log is present, no dropped log is
$PY - $OUT.tmp <<'PY' || { log "ABORT: log check failed"; exit 4; }
import json, os, sys
o = sys.argv[1]
logs = {json.loads(l)["log"] for l in open(os.path.join(o, "pool.jsonl")) if l.strip()}
miss = [x for x in logs if not os.path.exists(os.path.join(o, x))]
gone = [x.strip() for x in open(os.path.join(o, "dropped_logs.txt")) if os.path.exists(os.path.join(o, x.strip()))]
print("logs", len(logs), "missing", len(miss), "dropped still present", len(gone)); sys.exit(1 if miss or gone else 0)
PY
sha1sum $OUT.tmp/pool.jsonl | cut -c1-40 > $OUT.tmp/pool.sha1
mv $OUT.tmp $OUT
log "pool_r3h_9b: $(wc -l < $OUT/pool.jsonl) entries, sha1 $(cat $OUT/pool.sha1); $(head -1 $D/drop.log)"
~/bin/gbk.sh $OUT $DREL keep > $D/relay.log 2>&1 || { log "relay failed (see $D/relay.log)"; exit 5; }
log "relayed to gdrive:dopt_backup/$DREL"
log done
