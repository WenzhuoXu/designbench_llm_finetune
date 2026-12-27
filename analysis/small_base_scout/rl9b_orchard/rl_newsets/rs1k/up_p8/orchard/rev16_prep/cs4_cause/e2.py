"""e2.py: e1.jsonl -> by arm: violated specs, moves and outcomes by the parent's count of violated specs, the last specs, revisits."""
import collections, json, statistics as S, glob, os
import e1
R9 = e1.R9
med = lambda v: S.median(v) if v else float("nan")
mean = lambda v: sum(v) / len(v) if v else float("nan")
E = collections.defaultdict(list)
for l in open("e1.jsonl"):
    x = json.loads(l); E[(x["arm"], x["ep"])].append(x)
arms = list(dict.fromkeys(a for a, _ in E))
def pre(D):
    o = []
    for x in D:
        o.append(x)
        if x.get("feas"): break
    return o
print("first call: nv after call 1 by episode")
for a in arms: print(a, {ep: next(x["nv"] for x in E[(a, ep)] if "nv" in x) for (b, ep) in E if b == a})
print("\nmoves before the first feasible call, by the parent's number of violated specs")
for a in arms:
    for lo, hi, n in ((1, 1, "1"), (2, 2, "2"), (3, 9, ">=3")):
        s = [x for (b, ep), D in E.items() if b == a for x in pre(D) if "nv" in x and lo <= x["pnv"] <= hi]
        f = [v for x in s for v in x["fold"]]
        print(f"{a:8s} parent {n:4s} moves {len(s):3d} (by ep mean {len(s)/12:.1f}) feasible {sum(x['feas'] for x in s):2d} ({mean([x['feas'] for x in s]):.3f}) nv lower {mean([x['nv'] < x['pnv'] for x in s]):.2f} equal {mean([x['nv'] == x['pnv'] for x in s]):.2f} higher {mean([x['nv'] > x['pnv'] for x in s]):.2f} | nch {med([x['nch'] for x in s])} mean {mean([x['nch'] for x in s]):.1f} >1 {mean([x['nch'] > 1 for x in s]):.2f} fold med {med(f):.2f} | newest {mean([x['newest'] for x in s]):.2f} | think {med([x['think'] for x in s])}")
print("\nspecs violated: share of evaluated nodes before the first feasible call (mean over episodes)")
names = ["PM_min", "PM_max", "gain", "Ts", "PSRR_pos", "PSRR_neg", "CMRR", "vn", "vos_abs", "TC", "area"]
for a in arms:
    r = {n: mean([mean([n in x["viol"] for x in pre(D) if "nv" in x and not x["feas"]]) for (b, ep), D in E.items() if b == a and any(not x["feas"] for x in pre(D) if "nv" in x)]) for n in names}
    print(a, {k: round(v, 2) for k, v in r.items()})
print("\nthe specs of nodes with one violated spec, by episode: counts; calls from the first such node to feasible")
for (a, ep), D in sorted(E.items(), key=lambda z: (z[0][1], z[0][0])):
    p = [x for x in pre(D) if "nv" in x]
    one = [x for x in p if x["nv"] == 1]
    ff = next((x["call"] for x in p if x["feas"]), None)
    c = collections.Counter(next(iter(x["viol"])) for x in one)
    two = [x for x in p if x["nv"] == 2]
    c2 = collections.Counter("+".join(sorted(x["viol"])) for x in two)
    f1 = one[0]["call"] if one else None
    print(f"{ep:13s} {a:8s} first nv<=1 at {f1} feasible {ff} | one: {dict(c)} | two: {dict(c2.most_common(3))}")
print("\nrepeat of a design / refused / malformed")
for a in arms:
    c = collections.Counter(x["kind"] for (b, ep), D in E.items() if b == a for x in pre(D)); print(a, dict(c))
print("\nthink tokens by call band before feasible (median)")
for a in arms:
    print(a, {f"{lo}-{hi}": med([x["think"] for (b, ep), D in E.items() if b == a for x in pre(D) if x["think"] and lo <= x["t"] + 1 <= hi]) for lo, hi in ((1, 1), (2, 5), (6, 10), (11, 20), (21, 50))})
