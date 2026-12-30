#!/bin/bash
# d1u_fin_t2.sh : Task 10.6 (TASKS_round10.md section B), T2pub part, trace cpuonly. Finished q_40 of arm 1 (d1u) on its 60
#   held-out T2pub episodes (10 problems, seeds 0-5) with the adopted black-box finisher exactly as run_c2_fd.sh / r8_t2pub.sh
#   ran it for fcr1g17 (file of record t4r2/finn/fin_fd.py, one driver per episode on the last leader, WORKERS=1, leaders by
#   leaders.py md5 5db2fde2), then score_c2.py and paired_c2.py against fcr1g17's stored seeds 0-5 table r8/T2pub_fcr1g17_s0to5.json.
#   Episodes: the builder's Drive export of the Orchard reading d1u_eval (MD5SUMS written last); exits 2 if it is not there yet.
#   Out: done_c2/r10/{T2pub_d1u.json, paired_T2pub_d1u.{json,out}, lines_T2pub_d1u.md}, RUN_LOG_T2pub_d1u.txt.
set -uo pipefail
D=/trace/scratch/biosimmlab/wxu2/dopt; W=${WD1U:-$D/done_c2}; cd $W
PY=$D/envs/harness/bin/python; FD=$D/t4r2/finn/fin_fd.py; RC=/trace/home/wxu2/bin/rclone
PF=$D/data/families/t2pub_v1/heldout.jsonl; TAG=${TAGD1U:-d1u}; NE=${NED1U:-60}; NS=${NSD1U:-6}
SRC=${SRCD1U:-gdrive:dopt_backup/orchard/project/dopt_b1_9b/d1u_eval}; M=${MD1U:-d1u_qwen35_9b_g40}; SUB=meas/runs/sft/episodes_T2pub/$M
R=$W/r10; S=$R/src_$TAG; mkdir -p $R $S leaders logs out
log() { echo "$(date '+%F %T') [d1u t2pub] $*" | tee -a $R/RUN_LOG_T2pub_$TAG.txt; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 AGF_TMP=/tmp WORKERS=1
[ "$(md5sum $PF | cut -c1-8)" = d74694f2 ] || { log "ABORT: T2pub problem file md5"; exit 3; }
[ "$(md5sum $FD | cut -c1-8)" = bdab9384 ] || { log "ABORT: fin_fd.py md5"; exit 3; }
[ "$(md5sum code/leaders_t4rev.py | cut -c1-8)" = 5db2fde2 ] || { log "ABORT: leaders.py md5"; exit 3; }
[ -e out/T2pub_$TAG ] && { log "ABORT: out/T2pub_$TAG exists (no re-run of a filled cell)"; exit 3; }
timeout 120 $RC lsf "$SRC/MD5SUMS" --contimeout 20s 2>/dev/null | grep -q MD5SUMS || { log "MD5SUMS not on Drive yet"; exit 2; }
timeout 3600 $RC copy "$SRC" $S --include "/$SUB/**" --include /MD5SUMS > logs/pull_t2pub_$TAG.out 2>&1 || { log "ABORT: pull"; exit 3; }
grep "episodes_T2pub/$M/" $S/MD5SUMS | sed -E "s#^([0-9a-f]{32}) [ *].*/([^/]+)\$#\1  $SUB/\2#" > $S/md5_T2pub.txt
[ "$(grep -c . $S/md5_T2pub.txt)" = $NE ] || { log "ABORT: MD5SUMS lists $(grep -c . $S/md5_T2pub.txt) T2pub files of $M, need $NE"; exit 3; }
( cd $S && md5sum -c --quiet md5_T2pub.txt ) >> logs/pull_t2pub_$TAG.out 2>&1 || { log "ABORT: md5 check"; exit 3; }
EP=$S/$SUB
[ "$(ls $EP/*.jsonl | wc -l)" = $NE ] || { log "ABORT: $(ls $EP/*.jsonl | wc -l) episode files, need $NE"; exit 3; }
log "pulled $NE T2pub episodes, md5 ok ($(md5sum $S/MD5SUMS | cut -c1-8))"
$PY - $EP $PF $M $NS <<'PY' >> logs/check_t2pub_$TAG.out 2>&1 || { log "ABORT: episode check ($(tail -1 logs/check_t2pub_$TAG.out))"; exit 9; }
import collections, glob, json, os, sys
d, pf, m, ns = sys.argv[1:4] + [int(sys.argv[4])]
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
assert not bad and probs == pids and seeds == list(range(ns)) and len(cnt) == 10 * ns and max(cnt.values()) == 1 and meth == {m}
PY
log "episodes: $(tail -1 logs/check_t2pub_$TAG.out)"
$PY code/leaders_t4rev.py T2pub $EP leaders/T2pub_$TAG.json || { log "ABORT leaders"; exit 4; }
L=leaders/T2pub_$TAG.json
$PY -c "import json,sys; [print(e['episode'], len(e['leaders'])-1) for e in json.load(open(sys.argv[1])) if e['leaders']]" $L \
  > logs/tasks_T2pub_$TAG.txt
log "tasks $(wc -l < logs/tasks_T2pub_$TAG.txt) (episodes with a feasible leader)"
[ -n "${DRYD1U:-}" ] && { log "dry run: stop before the finishes"; exit 0; }
xargs -P ${NP:-60} -L 1 sh -c "$PY $FD T2pub $PF $L out/T2pub_$TAG \$0 \$1 >> logs/T2pub_${TAG}_\$0.log 2>&1" < logs/tasks_T2pub_$TAG.txt
log "finishes: $(ls out/T2pub_$TAG/*.json 2>/dev/null | grep -v -E 'calls|iters' | wc -l)"
$PY code/score_c2.py T2pub $PF $L out/T2pub_$TAG $TAG $R/T2pub_$TAG.json > $R/T2pub_$TAG.score.out 2>&1 || { log "ABORT score_c2"; exit 6; }
log "scored: $(grep -o '"q40_fin": [0-9.]*' $R/T2pub_$TAG.json | head -1)"
$PY code/paired_c2.py $PF $R/paired_T2pub_$TAG.json "arm1-fcr1g17=$R/T2pub_$TAG.json-r8/T2pub_fcr1g17_s0to5.json" \
  > $R/paired_T2pub_$TAG.out 2>&1; log "pair rc $?: $(cat $R/paired_T2pub_$TAG.out)"
$PY r8/r8_lines.py "arm1=$R/T2pub_$TAG.json" "fcr1g17=r8/T2pub_fcr1g17_s0to5.json" > $R/lines_T2pub_$TAG.md 2>&1
touch $R/D1U_T2PUB_DONE_$TAG
log "END"
