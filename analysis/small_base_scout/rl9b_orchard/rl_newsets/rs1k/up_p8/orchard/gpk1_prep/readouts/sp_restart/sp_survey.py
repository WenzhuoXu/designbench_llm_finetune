"""sp_survey.py: s_P per problem in the gpk1 pools against pool_pkb1 and the T1pub s table (s_table_imp1.json)."""
import glob, json, os, sys
from collections import defaultdict
R9 = "/project/community/wxu2/dopt_b1_9b"
B1C = sys.argv[1]                                  # DOPT_B1_CONFIGS
P = {"pkb1": f"{R9}/pool_pkb1/pool.jsonl", "bridge": f"{R9}/pool_gpk1c/pool.jsonl", "fixed27b": f"{R9}/pool_gpk1c/fixed_27b.jsonl"}
st = json.load(open(f"{B1C}/s_table_imp1.json"))
print("s_table_imp1 keys", list(st.keys())[:6], "n", len(st.get("s") or {}))
S = st.get("s") or {}
rows = {k: [json.loads(l) for l in open(v) if l.strip()] for k, v in P.items()}
for k, v in rows.items():
    fam = defaultdict(int)
    for e in v:
        fam[(e.get("family_id") or e.get("family"), e.get("phase"), e.get("cell"))] += 1
    print(k, len(v), "rows; keys of one row:", sorted(v[0].keys())[:40])
    print("   ", dict(fam))
# pool_pkb1: s_P values per (problem, family, phase)
vals = defaultdict(set)
none = defaultdict(int)
for e in rows["pkb1"]:
    key = (e.get("family_id"), e["problem_id"])
    sp = e.get("s_P")
    if sp is None:
        none[(e.get("family_id"), e.get("phase"))] += 1
    else:
        vals[key].add((e.get("phase"), round(float(sp), 6)))
print("pool_pkb1 rows without s_P by (family, phase):", dict(none))
pids = defaultdict(set)
for k in ("bridge", "fixed27b"):
    for e in rows[k]:
        pids[(e.get("family_id") or e.get("family"), e["problem_id"])].add(e.get("cell") or e.get("phase"))
print("problems in the gpk1 pools:", len(pids))
for (fam, pid), cells in sorted(pids.items()):
    v = sorted(vals.get((fam, pid), set()))
    print(f"  {fam} {pid} cells {sorted(cells)} pool_pkb1 (phase, s_P) {v[:6]} s_table {S.get(pid)}")
# problems of pool_pkb1 with more than one non-1 value
multi = {k: v for k, v in vals.items() if len({x[1] for x in v if x[1] != 1.0}) > 1}
print("pool_pkb1 problems with two values other than 1:", len(multi), list(multi.items())[:5])
