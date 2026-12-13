#!/bin/bash
# cs3's stored T2pub held-out episodes (drc j3517, 10 problems x seeds 0-2) rescored against the labelled T2pub v1 held-out
# file (trace data/families/t2pub_v1/heldout.jsonl of 12:02, sha256 46b3048a21b17da9: the unlabelled file plus
# witnesses_private.better on all ten) with dopt.rescore (coordinator 12-13 12:1x, CPU only): one run per seed (that
# seed's episode files) and one over the three seeds; table of S_B per problem and seed and the means, scale of record.
set -uo pipefail
W=/home/wxu/dopt_9b; T=$W/t2pub; H=$T/repo; SOLV=/storage/wxu/dopt/solvers
E=$T/meas_cs3/runs/sft/episodes_T2pub/cs3_qwen35_9b; PF=$T/data/heldout_lab.jsonl; O=$T/rescore_lab
[ "$(sha256sum < $PF | cut -c1-16)" = 46b3048a21b17da9 ] || { echo "ABORT: $PF sha256"; exit 2; }
export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh; export DOPT_CODE=$H PYTHONPATH=$H OMP_NUM_THREADS=1
mkdir -p $O
for k in 0 1 2; do
  EP=(); for f in $E/*__s$k.jsonl; do EP+=(--episodes $f); done
  $DOPT_PY -m dopt.rescore score "${EP[@]}" --problems $PF --out $O/cs3_s$k > $O/s$k.log 2>&1 \
    || { echo "ABORT: rescore seed $k ($(tail -2 $O/s$k.log))"; exit 3; }
done
$DOPT_PY -m dopt.rescore score --episodes $E --problems $PF --out $O/cs3_all > $O/all.log 2>&1 \
  || { echo "ABORT: rescore over seeds ($(tail -2 $O/all.log))"; exit 3; }
$DOPT_PY - $O <<'EOF'
import json, sys
O = sys.argv[1]
S = {k: json.load(open(f"{O}/cs3_s{k}.json")) for k in (0, 1, 2)}
A = json.load(open(f"{O}/cs3_all.json"))
rows = {r["problem_id"]: r for r in A["per_problem"]}
sc = {r["scale_of_record"] for r in A["per_problem"]}
assert len(sc) == 1, sc
sc = sc.pop()
src = {r["witness_source"] for r in A["per_problem"]}
P = sorted(rows)
per = {k: {r["problem_id"]: r[f"S_B_{sc}"] for r in S[k]["per_problem"] if r["seeds"] == 1} for k in S}
L = ["# cs3 (drc j3517) on T2pub v1 held-out, rescored against the labelled file (sha256 46b3048a21b17da9)", "",
     f"dopt.rescore score; scale of record {sc}; witnesses from {sorted(src)}; S_B = .7 mean(q_1..q_B) + .3 q_B.", "",
     "| problem | seed 0 | seed 1 | seed 2 | mean |", "|---|---|---|---|---|"]
f3 = lambda x: "-" if x is None else f"{x:.3f}"
for p in P:
    L.append(f"| {p} | {f3(per[0].get(p))} | {f3(per[1].get(p))} | {f3(per[2].get(p))} | {f3(rows[p][f'S_B_{sc}'])} |")
mk = {k: sum(per[k].values()) / len(per[k]) for k in per}
allm = sum(rows[p][f"S_B_{sc}"] for p in P) / len(P)
L.append(f"| mean over problems | {f3(mk[0])} | {f3(mk[1])} | {f3(mk[2])} | {f3(allm)} |")
agg = [a for a in A["aggregate"] if a["scale"] == sc]
L += ["", f"dopt.rescore aggregate ({sc}): " + "; ".join(f"{a['method']} S_B {f3(a['S_B'])}, failed {a['n_failed']}" for a in agg),
      f"Episodes per seed: {[len(per[k]) for k in (0, 1, 2)]}; problems {len(P)}."]
open(f"{O}/cs3_T2pub_lab.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
EOF
