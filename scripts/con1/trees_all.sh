#!/bin/bash
# trees_all.sh FAMILY [MODE] : the no-physics comparator TREES for one training family (11-28, parent's order after
# round 5), Orchard CPU, trees_facets.py (LightGBM per family on move + state features, trees.Featurizer; per metric the
# joint 'direction + size bin' label; output facets 'dir' = the joint argmax as before and, since 11-28, 'dir_marg' = the
# direction with the most probability summed over its bins), answering the held-out-problem questions of queries_v3.
#   MODE all (default)  every simulated transition of every training-split state of the family in the con1 states files
#                       (the 2M set's inputs, first line of a sid wins, off-menu copies first); no observation features
#   MODE obs            the 11-25 fit (main_prep.sh): the states of stage 1's facet rows (train_facet.jsonl, 15,857 states; the 11-25 masked rows file is gone, same states), every move of
#                       each), with the observation's own estimates (obs_features.py: photonics, engibench, circuit2)
# Before fitting: no training state of the family may sit on a problem of the test questions (queries_v3 problem_id) or
# of gen/bench_problems.jsonl; abort otherwise. Output (atomic, skipped when present):
#   $HOME/con1_trees/preds_trees_MODE_FAMILY.jsonl
set -uo pipefail
F=$1; MODE=${2:-all}
B=/project/community/wxu2/con1
R=${REPO:-$HOME/con1_repo_trees}/scripts/con1
O=$HOME/con1_trees
PY=/project/community/wxu2/rl/envs/sim/bin/python
Q=$B/noconf/queries_v3.jsonl
if [ "$MODE" = obs ]; then
  ST="$B/main/states_native_offmenu.jsonl.gz $B/gen/out/states_native_orch.jsonl.gz $B/data/states_native.jsonl.gz $B/data/states_native_drc_snap.jsonl.gz $B/gen/out/states_scripted.jsonl.gz"
  EXTRA="--rows $B/main/rows/train_facet.jsonl --obs-feats $B/main/obs_test.jsonl $B/main/obs_train.jsonl"
else
  ST="$B/main/states_native_offmenu.jsonl.gz $B/full/states_native_offmenu_rest.jsonl.gz $B/gen/out/states_native_orch.jsonl.gz $B/gen/out/states_scripted.jsonl.gz"
  EXTRA=""
fi
export PYTHONPATH=$B/pylib OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore TREES_THREADS=8 PYTHONDONTWRITEBYTECODE=1
mkdir -p $O/logs
OUTF=$O/preds_trees_${MODE}_$F.jsonl
[ -s "$OUTF" ] && { echo "=== $F $MODE: $OUTF exists, skipped"; exit 0; }
rm -f "$OUTF.part"
echo "=== $(date '+%F %T') host=$(hostname) job=${SLURM_JOB_ID:-none} family=$F mode=$MODE repo=$R ($(cat $R/../../GIT_COMMIT 2>/dev/null))"
"$PY" - "$F" "$Q" "$B/gen/bench_problems.jsonl" $ST <<'EOF' || { echo "ABORT: overlap check failed"; exit 6; }
import gzip, json, os, sys, collections
fam, qp, bp, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
test = {json.loads(l)["problem_id"] for l in open(qp)}
bench = set()
for l in open(bp):
    r = json.loads(l)
    for d in (r, r.get("spec") or {}):
        if isinstance(d, dict) and d.get("problem_id"):
            bench.add(d["problem_id"])
c = collections.Counter(); seen = set()
for p in files:
    if not os.path.exists(p):
        c["missing file " + p] += 1
        continue
    for l in gzip.open(p, "rt"):
        st = json.loads(l)
        if st.get("variant") != fam or st["sid"] in seen:
            continue
        seen.add(st["sid"])
        c["states"] += 1
        c["split " + str(st.get("split"))] += 1
        c["on a test problem"] += st.get("problem_id") in test
        c["on a bench problem"] += st.get("problem_id") in bench
        if st.get("split") == "train":
            c["train transitions"] += len(st.get("moves") or [])
print("overlap check", fam, dict(c))
sys.exit(1 if c["on a test problem"] or c["on a bench problem"] else 0)
EOF
"$PY" "$R/trees_facets.py" --train $ST $EXTRA --queries "$Q" --families "$F" --out "$OUTF.part" > "$O/logs/trees_${MODE}_$F.log" 2>&1
RC=$?; tail -3 "$O/logs/trees_${MODE}_$F.log"
[ $RC -eq 0 ] && grep -q TREES_FACETS_DONE "$O/logs/trees_${MODE}_$F.log" && mv "$OUTF.part" "$OUTF" && echo "=== $(date '+%F %T') $F $MODE done: $(wc -l < $OUTF) lines"
exit $RC
