"""Review 12-29, Task 9.5: Job 4's paired tables on both q scales, by n and start type, on the 24 and the 15 stored-label boards.

Reads the per-episode values t1020.py wrote (both scales, checked there against task42's stored-scale numbers) and the
start types of read_job4.py; computes nothing from episodes itself.  Pair A - B: mean over seeds per board (seeds both
lines have), then mean over boards; se boards = sd/sqrt(boards); se seeds = sd(per-seed mean over boards)/sqrt(3), only
where every board has all three seeds in both lines.
usage: python3 -I t95.py R1_TABLES.json SCORE.jsonl READ_AFTER.json OUT_PREFIX
"""
import collections, json, math, statistics, sys

tab, score, rd, outp = sys.argv[1:5]
E = json.load(open(tab))["episodes"]["train"]
P = {r["problem_id"]: r for r in (json.loads(l) for l in open(score) if l.strip())}
st = json.load(open(rd))["start_type"]
S3 = (0, 1, 2)
mean = lambda x: sum(x) / len(x)
se = lambda x: statistics.stdev(x) / math.sqrt(len(x)) if len(x) > 1 else None
nn = lambda p: int(P[p]["group_id"].rsplit("/n", 1)[1])
al = sorted(P)
lab = [p for p in al if "job4_better" not in P[p].get("relabel", {})]
PAIRS = (("mpr1", "fcr1g17"), ("base27b", "fcr1g17"), ("fcr1g17", "cs3"))
KEYS = (("S_log", "dS_40 log"), ("f_log", "d finished q_40 log"), ("S_linear", "dS_40 lin"), ("f_linear", "d finished q_40 lin"), ("q_log", "dq_40 raw log"), ("q_linear", "dq_40 raw lin"))


def groups(ps):
    g = collections.OrderedDict([("all", ps)])
    for n in (4, 5, 6, 7):
        g["n%d" % n] = [p for p in ps if nn(p) == n]
    ts = [t for t in ("repair", "full-spreader", "other feasible") if any(st[p] == t for p in ps)]
    for t in ts:
        g["start " + t] = [p for p in ps if st[p] == t]
    for n in (4, 5, 6, 7):
        for t in ts:
            g["n%d x start %s" % (n, t)] = [p for p in ps if nn(p) == n and st[p] == t]
    return collections.OrderedDict((k, v) for k, v in g.items() if v)


def pair(A, B, ps, k):
    d = {}
    for p in ps:
        for s in S3:
            a, b = E[A].get("%s__s%d" % (p, s)), E[B].get("%s__s%d" % (p, s))
            if a and b and a[k] is not None and b[k] is not None:
                d.setdefault(p, {})[s] = a[k] - b[k]
    if not d:
        return None
    bm = [mean(list(v.values())) for v in d.values()]
    full = all(len(v) == 3 for v in d.values())
    return {"d": mean(bm), "se_b": se(bm), "se_s": se([mean([v[s] for v in d.values()]) for s in S3]) if full else None,
            "boards": len(bm), "episodes": sum(map(len, d.values())), "up": sum(x > 1e-12 for x in bm), "down": sum(x < -1e-12 for x in bm)}


g3 = lambda x: "-" if x is None else "%.3f" % x
c = lambda x: "-" if x is None else "%+.3f (%s; %s) %d/%d" % (x["d"], g3(x["se_b"]), g3(x["se_s"]), x["up"], x["down"])
out = ["# Task 9.5: Job 4 paired tables, both q scales", "",
       "d (se boards; se seeds) boards up/down. Episodes per line: %s. Boards with no log value are left out of the log columns." % {k: len(v) for k, v in E.items()}, ""]
res = {}
for A, B in PAIRS:
    for nm, ps in (("24 boards", al), ("15 stored-label boards", lab)):
        out += ["## %s - %s, %s" % (A, B, nm), "", "| group | boards | episodes | " + " | ".join(h for _, h in KEYS) + " |", "|---|---|---|" + "---|" * len(KEYS)]
        for g, q in groups(ps).items():
            r = {k: pair(A, B, q, k) for k, _ in KEYS}
            res["%s-%s|%s|%s" % (A, B, nm, g)] = r
            z = r["S_linear"]
            out.append("| %s | %d | %d | %s |" % (g, z["boards"] if z else 0, z["episodes"] if z else 0, " | ".join(c(r[k]) for k, _ in KEYS)))
        out.append("")
json.dump(res, open(outp + ".json", "w"), indent=1)
open(outp + ".md", "w").write("\n".join(out) + "\n")
