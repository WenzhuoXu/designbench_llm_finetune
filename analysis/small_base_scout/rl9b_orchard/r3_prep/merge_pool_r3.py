"""pool_r3_9b = pool_v1_9b + the initial states of the r3 add-on problems (r3 item 4).

  python merge_pool_r3.py V1_DIR ADD_DIR OUT_DIR CHECK_BUNDLE_JSON      (PYTHONPATH = harness 55159df : impl)

- pool_v1_9b's entries are copied unchanged.
- Add-on entries (source initial, upto 0) are admitted only for problems whose design #0 re-solve under the solver
  bundle reproduced the stored reading (dopt.solver_check "exact"); the others are listed in the report.
- s_P of every add-on entry is recomputed with pool_v1_9b's family units (dopt_rl.reward.objective_scale), so a problem
  without a nonzero supplied objective (T4 bare-board repair starts) gets the same family unit as the 200 train
  problems, not the median over the add-on problems that `pool build` computed for them.
- family_units.json = pool_v1_9b's; pool.jsonl sorted as pool.build sorts; written last.
The caller hard-links both episodes/ directories into OUT_DIR/episodes before this runs."""
import json
import os
import sys
from collections import Counter

from dopt.families import family_of
from dopt_rl.reward import objective_scale

v1, add, out, chk = sys.argv[1:5]
units = json.load(open(os.path.join(v1, "family_units.json")))
E1 = [json.loads(l) for l in open(os.path.join(v1, "pool.jsonl")) if l.strip()]
EA = [json.loads(l) for l in open(os.path.join(add, "pool.jsonl")) if l.strip()]
check = json.load(open(chk))
exact = {r["problem_id"]: bool(r.get("exact")) for r in check["rows"]}
ids1, pids1 = {e["prefix_id"] for e in E1}, {e["problem_id"] for e in E1}
kept, not_exact, s_changed = [], [], []
for e in EA:
    assert e["source"] == "initial" and e["upto"] == 0, e["prefix_id"]
    assert e["prefix_id"] not in ids1 and e["problem_id"] not in pids1, e["problem_id"]
    if not exact.get(e["problem_id"], False):
        not_exact.append(e["problem_id"])
        continue
    path = os.path.join(add, e["log"])
    with open(path, encoding="utf-8") as f:
        h = json.loads(f.readline())
    assert h["type"] == "header" and h["problem"]["problem_id"] == e["problem_id"], path
    p = h["problem"]
    s = objective_scale(p, units.get(family_of(p["family"])))
    if abs(s - float(e["s_P"])) > 1e-12 * max(1.0, abs(s)):
        s_changed.append([e["problem_id"], e["s_P"], s])
    e["s_P"] = float(s)
    assert os.path.exists(os.path.join(out, e["log"])), e["log"]
    kept.append(e)
entries = E1 + kept
entries.sort(key=lambda e: (e["family_id"], e["problem_id"], e["source"], e["upto"], e["prefix_id"]))
assert len({e["prefix_id"] for e in entries}) == len(entries)
with open(os.path.join(out, "family_units.json"), "w", encoding="utf-8") as f:
    json.dump(units, f, indent=1)
by = Counter(e["stratum"] for e in entries)
rep = {
    "n_prefixes": len(entries), "from_pool_v1_9b": len(E1), "added_initial": len(kept),
    "added_by_stratum": dict(sorted(Counter(e["stratum"] for e in kept).items())),
    "added_by_family": dict(sorted(Counter(e["family_id"] for e in kept).items())),
    "addon_entries_built": len(EA), "not_admitted_solver_check": not_exact,
    "s_P_recomputed_with_pool_v1_9b_units": s_changed, "family_units": units,
    "by_stratum": dict(sorted(by.items())),
    "by_source": dict(Counter(e["source"] for e in entries)),
    "solver_check": {k: check.get(k) for k in ("host", "cpu", "n", "n_exact", "n_bitwise", "max_rel_diff", "solvers")},
    "pool_v1_9b_report": json.load(open(os.path.join(v1, "pool_report.json"))),
    "addon_report": json.load(open(os.path.join(add, "pool_report.json"))),
}
with open(os.path.join(out, "pool_report.json"), "w", encoding="utf-8") as f:
    json.dump(rep, f, indent=1)
tmp = os.path.join(out, "pool.jsonl.tmp")
with open(tmp, "w", encoding="utf-8", newline="\n") as f:
    for e in entries:
        f.write(json.dumps(e) + "\n")
os.replace(tmp, os.path.join(out, "pool.jsonl"))
print(json.dumps({k: rep[k] for k in ("n_prefixes", "from_pool_v1_9b", "added_initial", "added_by_family",
                                      "addon_entries_built", "not_admitted_solver_check", "added_by_stratum")}))
print("s_P changed:", len(s_changed), s_changed[:8])
