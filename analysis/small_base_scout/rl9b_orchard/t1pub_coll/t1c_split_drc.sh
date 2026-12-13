#!/bin/bash
# T1pub list split (coordinator 12-13 10:3x: "Keep drc on the list in draw order, and prepare the Orchard node to take the same
# unit list ... the list split so no unit is done twice"): drc keeps the first K states of the draw order of
# states_t1pub_v2.jsonl (block 1 = the 21 lowest orders, then the new draw), Orchard takes the rest (states_orch.jsonl, worked
# from the back). Installs the drc list as states_t1pub.jsonl by temp name + mv (each t1c_drc.sh run reads it at its start),
# rewrites MD5SUMS_t1c, and pushes Orchard's inputs to Drive gdrive:dopt_backup/lab27/t1c_xfer (pool2, both lists, MANIFEST.md5).
#   bash t1c_split_drc.sh K
set -euo pipefail
C=/home/wxu/dopt_9b/t1pub/coll; K=$1; V=$C/states_t1pub_v2.jsonl; D=gdrive:dopt_backup/lab27/t1c_xfer; X=$C/xfer_orch
log() { echo "=== $(date '+%F %T') [t1c split] $*" | tee -a $C/LOG.txt; }
[ -s $V ] && [ -s $C/pool2/pool.jsonl ] || { echo "ABORT: $V or pool2 missing"; exit 2; }
python3 -c '
import json, sys
v, k, a, o = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
rows = sorted((json.loads(l) for l in open(v) if l.strip()), key=lambda e: int(e["order"]))
assert 21 <= k < len(rows), (k, len(rows))
with open(a, "w", newline="\n") as f:
    f.writelines(json.dumps(e, sort_keys=True) + "\n" for e in rows[:k])
with open(o, "w", newline="\n") as f:
    f.writelines(json.dumps(e, sort_keys=True) + "\n" for e in rows[k:])
print(len(rows), k, len(rows) - k, rows[k - 1]["order"], rows[k]["order"])
' $V $K $C/.states_drc.tmp $C/.states_orch.tmp > $C/logs/split.out
read n k no lastd firsto < $C/logs/split.out
mv $C/.states_drc.tmp $C/states_t1pub.jsonl
(cd $C && md5sum lab27_collect.py states_t1pub.jsonl pool/pool.jsonl t1c_drc.sh t1c_env.sh > MD5SUMS_t1c.new && mv MD5SUMS_t1c.new MD5SUMS_t1c)
rm -rf $X && mkdir -p $X && cp -a $C/pool2 $X/pool2 && mv $C/.states_orch.tmp $X/states_orch.jsonl && cp $V $X/states_t1pub_v2.jsonl
(cd $X && find . -type f ! -name MANIFEST.md5 | sort | xargs md5sum > MANIFEST.md5)
rclone sync $X $D --transfers 8 -q
rclone check $X $D --one-way -q && log "split at K=$K of $n: drc states_t1pub.jsonl = orders up to $lastd ($k states), Orchard states_orch.jsonl from order $firsto ($no states); MD5SUMS_t1c rewritten; Orchard inputs on Drive (t1c_xfer, $(wc -l < $X/MANIFEST.md5) files)"
