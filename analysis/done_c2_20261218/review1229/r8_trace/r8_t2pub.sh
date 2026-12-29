#!/bin/bash
# Review 12-29 round 8, Task 8.6 (trace CPU part): T2pub finishes of the stored seeds 3-5 episodes of cs3 and fcr1g17 with
# the adopted black-box finisher, exactly as run_c2_fd.sh runs its T2pub part (file of record t4r2/finn/fin_fd.py, one
# driver per episode on the last leader = the design held at call B, WORKERS=1), on leaders built on drc by
# t4rev/finn/leaders.py (r8_cpu.sh). Then score_c2.py, the join with the stored seeds 0-2 tables, and paired_c2.py on
# seeds 0-5 and 3-5.
set -uo pipefail
D=/trace/scratch/biosimmlab/wxu2/dopt; W=$D/done_c2; cd $W
PY=$D/envs/harness/bin/python; FD=$D/t4r2/finn/fin_fd.py
PF=$D/data/families/t2pub_v1/heldout.jsonl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 AGF_TMP=/tmp WORKERS=1
[ "$(md5sum $PF | cut -c1-8)" = d74694f2 ] || { echo "ABORT: T2pub problem file md5"; exit 3; }
mkdir -p leaders logs out r8
for TAG in cs3_s35 fcr1g17_s35; do
  [ -e leaders/T2pub_$TAG.json ] && { echo "ABORT: leaders/T2pub_$TAG.json exists"; exit 3; }
  cp -p r8/T2pub_$TAG.json leaders/T2pub_$TAG.json
done
for TAG in cs3_s35 fcr1g17_s35; do
  L=leaders/T2pub_$TAG.json
  $PY -c "import json,sys; [print(e['episode'], len(e['leaders'])-1) for e in json.load(open(sys.argv[1])) if e['leaders']]" $L \
    > logs/tasks_T2pub_$TAG.txt
  echo "T2pub $TAG tasks $(wc -l < logs/tasks_T2pub_$TAG.txt) start $(date +%s)"
  ( xargs -P 64 -L 1 sh -c \
      "$PY $FD T2pub $PF $L out/T2pub_$TAG \$0 \$1 >> logs/T2pub_${TAG}_\$0.log 2>&1" < logs/tasks_T2pub_$TAG.txt
    echo "T2pub $TAG DONE $(date +%s) files $(ls out/T2pub_$TAG/*.json 2>/dev/null | grep -v calls | grep -v iters | wc -l)" ) &
done
wait
for TAG in cs3_s35 fcr1g17_s35; do
  $PY code/score_c2.py T2pub $PF leaders/T2pub_$TAG.json out/T2pub_$TAG $TAG tables/T2pub_$TAG.json > tables/T2pub_$TAG.score.out 2>&1
  echo "score T2pub $TAG rc $?"
done
$PY - <<'PY'
import json
for L in ("cs3", "fcr1g17"):
    for lo, files in ((0, ["tables/T2pub_%s.json" % L]), (3, [])):
        files = files + ["tables/T2pub_%s_s35.json" % L]
        eps, seen = [], set()
        for f in files:
            for e in json.load(open(f))["episodes"]:
                k = (e["problem_id"], e["seed"]); assert k not in seen, (f, k); seen.add(k); eps.append(e)
        assert len(eps) == 10 * (6 - lo), (L, lo, len(eps))
        json.dump({"summary": {"joined": files}, "episodes": eps}, open("r8/T2pub_%s_s%dto5.json" % (L, lo), "w"), indent=1)
        print(L, lo, len(eps))
PY
for R in 0 3; do
  $PY code/paired_c2.py $PF r8/paired_T2pub_fin_s$R-5.json \
    "fcr1g17-cs3=r8/T2pub_fcr1g17_s${R}to5.json-r8/T2pub_cs3_s${R}to5.json" > r8/paired_T2pub_fin_s$R-5.out 2>&1
  echo "pair seeds $R-5 rc $?"; cat r8/paired_T2pub_fin_s$R-5.out
done
echo "ALL DONE r8 T2pub"
