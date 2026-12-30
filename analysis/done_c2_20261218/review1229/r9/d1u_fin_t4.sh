#!/bin/bash
# d1u_fin_t4.sh : Task 10.6 (TASKS_round10.md section B), T4 part, drc nice-19 CPU. Finished q_40 of arm 1 (d1u) on its 90
#   held-out T4 episodes (present ten boards, seeds 0-8), paired with fcr1g17's stored finished values (seeds 0-8), with the
#   same leaders.py / fin_c2_t3t4.py / score_c2.py chain and problem file the fcr1g17 tables used.
#   Episodes: the builder's Drive export of the Orchard reading d1u_eval (MD5SUMS written last), pulled here and md5-checked.
#   Out: rev1229/d1u/tables/{T4_d1u.json, T4_fcr1g17_s0-8.json, paired_T4_d1u.{json,out}, lines_T4_d1u.md}, D1U_T4_DONE.
set -uo pipefail
D=/storage/wxu/done_c2; C=$D/code; X=${XD1U:-$D/rev1229/d1u}; T=$X/tables; PF=$D/data/T4.jsonl
SRC=${SRCD1U:-gdrive:dopt_backup/orchard/project/dopt_b1_9b/d1u_eval}; M=${MD1U:-d1u_qwen35_9b_g40}; SUB=meas/runs/sft/episodes_T4/$M
mkdir -p $T $X/src $X/fin/leaders $X/fin/T4 $X/logs
log() { echo "$(date '+%F %T') [d1u t4] $*" | tee -a $X/RUN_LOG_T4.txt; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-4}
source /storage/wxu/dopt/solvers/env.sh > /dev/null 2>&1; HPY=$DOPT_PY

log "waiting for $SRC/MD5SUMS"
until timeout 120 rclone lsf "$SRC/MD5SUMS" --contimeout 20s 2>/dev/null | grep -q MD5SUMS; do sleep 600; done
for try in 1 2 3 4 5 6; do
  ok=1
  timeout 3600 rclone copy "$SRC" $X/src --include "/$SUB/**" --include /MD5SUMS > $X/logs/pull_t4.$try.out 2>&1 || ok=0
  # MD5SUMS lines for this folder (any path prefix), rewritten to the pulled location
  grep "episodes_T4/$M/" $X/src/MD5SUMS | sed -E "s#^([0-9a-f]{32}) [ *].*/([^/]+)\$#\1  $SUB/\2#" > $X/src/md5_T4.txt
  [ "$(grep -c . $X/src/md5_T4.txt)" = 90 ] || { log "try $try: MD5SUMS lists $(grep -c . $X/src/md5_T4.txt) T4 files of $M, need 90"; ok=0; }
  [ $ok = 1 ] && ( cd $X/src && md5sum -c --quiet md5_T4.txt ) >> $X/logs/pull_t4.$try.out 2>&1 || ok=0
  [ "$(ls $X/src/$SUB/*.jsonl 2>/dev/null | wc -l)" = 90 ] || ok=0
  [ $ok = 1 ] && break
  log "pull try $try failed: $(tail -1 $X/logs/pull_t4.$try.out)"; [ $try = 6 ] && { log "ABORT: pull failed 6 times"; exit 3; }
  sleep 1800
done
EP=$X/src/$SUB
log "pulled 90 T4 episodes, md5 ok ($(md5sum $X/src/MD5SUMS | cut -c1-8))"
$HPY - $EP $PF $M <<'PY' >> $X/logs/check.out 2>&1 || { log "ABORT: episode check ($(tail -1 $X/logs/check.out))"; exit 9; }
import collections, glob, json, os, sys
d, pf, m = sys.argv[1:4]
pids = {json.loads(l)["problem_id"] for l in open(pf) if l.strip()}
cnt, bad, meth = collections.Counter(), [], set()
for f in sorted(glob.glob(d + "/*.jsonl")):
    lines = open(f).read().rstrip("\n").split("\n")
    head, foot = json.loads(lines[0]), json.loads(lines[-1])
    if foot.get("type") != "footer" or foot.get("failed"):
        bad.append(os.path.basename(f))
    cnt[(head["problem_id"], int(head["seed"]))] += 1; meth.add(head.get("method"))
probs = {p for p, _ in cnt}; seeds = sorted({s for _, s in cnt})
print("files", sum(cnt.values()), "unclean", bad[:5], "problems", len(probs), "seeds", seeds, "methods", sorted(meth))
assert not bad and probs == pids and seeds == list(range(9)) and len(cnt) == 90 and max(cnt.values()) == 1
assert meth == {m}
PY
log "episodes: $(tail -1 $X/logs/check.out)"
cd $D
nice -n 19 python3 /storage/wxu/dopt/t4rev/finn/leaders.py T4 $EP $X/fin/leaders/T4_d1u.json || { log "ABORT leaders"; exit 4; }
( cd /storage/wxu/dopt/t4rev && PYTHONPATH=harness:../fin_t4 nice -n 19 ./env/bin/python $C/fin_c2_t3t4.py T4 $PF \
    $X/fin/leaders/T4_d1u.json $X/fin/T4 d1u > $X/logs/fin_d1u.log 2>&1 ) || { log "ABORT finisher"; exit 5; }
log "finisher done ($(find $X/fin/T4 -name 'd1u__*.json' | wc -l) files)"
( cd $X && PYTHONPATH=/storage/wxu/dopt/repo/harness nice -n 19 python3 $C/score_c2.py T4 $PF fin/leaders/T4_d1u.json fin/T4 d1u \
    tables/T4_d1u.json > tables/T4_d1u.json.score.out 2>&1 ) || { log "ABORT score_c2"; exit 6; }
log "scored: $(grep -o '"q40_fin": [0-9.]*' $T/T4_d1u.json | head -1)"
$HPY - $D $T <<'PY' >> $X/logs/join.out 2>&1 || { log "ABORT join fcr1g17"; exit 7; }
import json, sys
D, T = sys.argv[1:3]
files = ["tables/T4_fcr1g17.json", "tables/T4_fcr1g17_s35.json", "tables/T4_fcr1g17_s68.json"]
eps, seen = [], set()
for f in files:
    for e in json.load(open(D + "/" + f))["episodes"]:
        k = (e["problem_id"], int(e["seed"])); assert k not in seen, (f, k); seen.add(k); eps.append(e)
assert len(eps) == 90 and {s for _, s in seen} == set(range(9)), len(eps)
json.dump({"summary": {"joined": files, "seeds": "0-8"}, "episodes": eps}, open(T + "/T4_fcr1g17_s0-8.json", "w"), indent=1)
print("fcr1g17", len(eps))
PY
nice -n 19 python3 $C/paired_c2.py $PF $T/paired_T4_d1u.json "arm1-fcr1g17=$T/T4_d1u.json-$T/T4_fcr1g17_s0-8.json" \
  > $T/paired_T4_d1u.out 2>&1; log "pair rc $?: $(cat $T/paired_T4_d1u.out)"
nice -n 19 python3 $C/r8/r8_lines.py "arm1=$T/T4_d1u.json" "fcr1g17=$T/T4_fcr1g17_s0-8.json" > $T/lines_T4_d1u.md 2>&1
touch $X/D1U_T4_DONE
log "END"
