"""Facts for the step-5 row mix (coordinator 12-13), read from files only, on the Orchard login node.
 1. per round: T4 states, problems, and the continuation logs in run*/C by role, with their counted calls;
 2. v4 T4 train records against the v4.2 train records: shared problem ids, and the fields that differ on shared ids;
 3. the T4 rev2 solve time from the harness_r5 solver check (cpu_s)."""
import collections, glob, json, os
L = "/project/community/wxu2/dopt_b1_9b/lab27"
V4 = "/project/community/wxu2/dopt/data/families/v4/T4/train.jsonl"
V42 = L + "/r5/data/T4_v42_train_prelim.jsonl"
rounds = [("r1", "states_lab27.jsonl", "run"), ("r2", "states_lab27_r2.jsonl", "run2"),
          ("r3", "states_lab27_r3.jsonl", "run3"), ("r4", "states_lab27_r4.jsonl", "run4")]
allp = set()
for name, st, rd in rounds:
    S = [json.loads(l) for l in open(os.path.join(L, st))]
    t4 = {s["sid"]: s for s in S if s["family_id"] == "T4"}
    allp |= {s["problem_id"] for s in t4.values()}
    by = collections.Counter(); calls = collections.Counter(); dec = collections.Counter(); ex = None
    for f in glob.glob(os.path.join(L, rd, "C", "*.jsonl")):
        u = os.path.basename(f)[:-6]
        sid = next((k for k in t4 if u.startswith(k + "_") or u.startswith(k + ".")), None)
        if sid is None:
            continue
        role = "g27" if "g27" in u else ("cs3" if "cs3" in u else "other")
        R = [json.loads(l) for l in open(f)]
        D = [r for r in R if r.get("type") == "decision"]
        by[role] += 1; dec[role] += len(D)
        calls[role] += sum(1 for d in D if (d.get("outcome") or {}).get("kind") in ("solve", "divergence"))
        if ex is None and D:
            ex = (u, [r.get("type") for r in R][:3], sorted(D[0].keys()), sorted((D[0].get("parsed") or {}).keys()),
                  sorted((D[0].get("node") or {}).keys()))
    print(name, st, "T4 states", len(t4), "problems", len({s['problem_id'] for s in t4.values()}),
          "prefix calls (sum of calls at the state)", sum(int(s.get("calls") or 0) for s in t4.values()),
          "| units", dict(by), "decisions", dict(dec), "solves", dict(calls))
    if ex:
        print("  example unit", ex[0], "record types", ex[1], "\n  decision keys", ex[2], "\n  parsed keys", ex[3], "\n  node keys", ex[4])
A = {json.loads(l)["problem_id"]: json.loads(l) for l in open(V4)}
B = {json.loads(l)["problem_id"]: json.loads(l) for l in open(V42)}
sh = sorted(set(A) & set(B))
print("v4 train", len(A), "v4.2 train", len(B), "shared ids", len(sh), "| round 1-4 T4 problems", len(allp),
      "of them in v4.2", len(allp & set(B)))
diffk = collections.Counter(); same_d0 = 0
for p in sh:
    a, b = A[p], B[p]
    for k in set(a) | set(b):
        if a.get(k) != b.get(k):
            diffk[k] += 1
    if a.get("design0") == b.get("design0") or a.get("initial_design") == b.get("initial_design"):
        same_d0 += 1
print("fields that differ on shared ids:", dict(diffk), "| design0 equal on", same_d0)
k0 = sorted(set(next(iter(A.values()))) ); print("v4 record keys", k0)
c = json.load(open(L + "/run5/checks/orchard-community-4.T4.json"))
print("T4 rev2 check:", {k: c[k] for k in c if k not in ("rows",)})
print("  rows timing:", [ {k: r.get(k) for k in ("problem_id", "solve_s", "cpu_s", "exact")} for r in c.get("rows", [])][:3])
