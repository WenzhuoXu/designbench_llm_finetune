import collections, json, re
D = {}
for l in open("scan_designs.jsonl"):
    v = json.loads(l); D[(v["c"], v["key"])] = v
print("param names", list(next(iter(D.values()))["params"].items())[:8])
T = collections.defaultdict(collections.Counter); V = collections.defaultdict(collections.Counter); shown = 0
for l in open("scan_edits.jsonl"):
    c, st, a, txt, pk, k, pf, ok = json.loads(l)
    if a != "b1_learner" or not pk:
        continue
    ops = re.findall(r"([A-Z_]{3,})\(([^()]*)\)", txt)
    n = len(ops)
    T[c]["edits"] += 1; T[c]["ops"] += n
    for v, _ in ops: V[c][v] += 1
    if pf:
        T[c]["parent feasible"] += 1; T[c]["-> infeasible"] += (not ok)
        if n == 1:
            T[c]["1 op, parent feasible"] += 1; T[c]["1 op -> infeasible"] += (not ok)
    elif ok:
        T[c]["infeasible -> feasible"] += 1
    if shown < 6 and n: print(txt[:200]); shown += 1
for c in sorted(T): print(c, dict(T[c]), dict(V[c].most_common(9)))
# steps between a parent and its child: how many stored parameters differ
for c in sorted(T):
    logs = {v["log"].split("/")[-1].split("__")[0] if v["stage"] != "tlc17b" else v["log"].split("/")[-1].split("_c")[0] for v in D.values() if v["c"] == c and v["feasible"] and v["actor"] == "b1_learner"}
    print(c, "start states or chains the learner's feasible designs came from:", len(logs))
