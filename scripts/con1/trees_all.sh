#!/bin/bash
# trees_all.sh FAMILY : the no-physics comparator TREES for one training family (11-28, parent's order after round 5),
# Orchard CPU. trees_facets.py (LightGBM per family on move + state features, trees.Featurizer) trained on every
# simulated transition of every training-split state of the family in the con1 states files (the 2M set's inputs, first
# line of a sid wins, off-menu copies first), answering the held-out-problem questions of queries_v3.jsonl. No
# observation features (obs_features.py has them only for the stage-1 rows' states; that fit is main/preds_trees.jsonl).
# Before fitting: no training state may sit on a problem of the test questions (queries_v3 problem_id) or of
# gen/bench_problems.jsonl; abort otherwise. Output (atomic, skipped when present): $HOME/con1_trees/preds_trees_all_FAMILY.jsonl
#   sbatch -p general -A ccm -c 8 --mem=96G -t 6:00:00 --array=0-7 -o $HOME/con1_trees/logs/trees_%A_%a.out \
#     --wrap 'F=(circuit2 engibench frame3d2 grid2 grid2op photonics seir2 traffic2); bash $HOME/con1_trees/trees_all.sh ${F[$SLURM_ARRAY_TASK_ID]}'
set -uo pipefail
F=$1
B=/project/community/wxu2/con1
R=${REPO:-$HOME/con1_repo_unc}/scripts/con1
O=$HOME/con1_trees
PY=/project/community/wxu2/rl/envs/sim/bin/python
Q=$B/noconf/queries_v3.jsonl
ST="$B/main/states_native_offmenu.jsonl.gz $B/full/states_native_offmenu_rest.jsonl.gz $B/gen/out/states_native_orch.jsonl.gz $B/gen/out/states_scripted.jsonl.gz"
export PYTHONPATH=$B/pylib OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore TREES_THREADS=8 PYTHONDONTWRITEBYTECODE=1
mkdir -p $O/logs
OUTF=$O/preds_trees_all_$F.jsonl
[ -s "$OUTF" ] && { echo "=== $F: $OUTF exists, skipped"; exit 0; }
echo "=== $(date '+%F %T') host=$(hostname) job=${SLURM_JOB_ID:-none} family=$F repo=$R ($(cat $R/../../GIT_COMMIT 2>/dev/null))"
"$PY" - "$F" "$Q" "$B/gen/bench_problems.jsonl" $ST <<'EOF' || { echo "ABORT: overlap check failed"; exit 6; }
import gzip, json, sys, collections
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
"$PY" "$R/trees_facets.py" --train $ST --queries "$Q" --families "$F" --out "$OUTF.part" > "$O/logs/trees_all_$F.log" 2>&1
RC=$?; tail -3 "$O/logs/trees_all_$F.log"
[ $RC -eq 0 ] && grep -q TREES_FACETS_DONE "$O/logs/trees_all_$F.log" && mv "$OUTF.part" "$OUTF" && echo "=== $(date '+%F %T') $F done: $(wc -l < $OUTF) lines"
exit $RC
