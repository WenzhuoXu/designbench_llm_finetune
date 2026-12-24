"""vis2.py: stored records only. T4|improve: stage 14's 27B windows against pool_mpr1's admission (think cap, whole window or suffix)."""
import collections, glob, hashlib, io, json, os, statistics as st, sys, contextlib
R9 = "/project/community/wxu2/dopt_b1_9b"; B = R9 + "/mpr1_build"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(open(B + "/logs/vis.py").read())
CAPT = 4672.5
roots = {}
for t in Tn.values():
    d = os.path.dirname(t["log"])
    roots.setdefault(os.path.basename(d), d)
def dec(log):
    out = []
    for l in open(log):
        if l.strip():
            r = json.loads(l)
            if r["type"] == "decision": out.append(r)
    return out
def stage(rd, k):
    for f in glob.glob(rd + "/stage_*.json"):
        s = json.load(open(f))
        if s.get("stage") == k: return s
res, no = [], Ct()
for pid, e in S14.items():
    rd = roots.get(e["root_id"])
    if rd is None: no["root not among the enumerated logs"] += 1; continue
    s = stage(rd, e["tree_stage"])
    if s is None: no["stage"] += 1; continue
    b = next((x for x in s["branches"] if x.get("branch") == e["t_branch"]), None)
    p = rd + "/" + os.path.basename(b.get("log") or "-")
    if not os.path.exists(p): no["branch log"] += 1; continue
    D = dec(p)
    lg = e["log"] if os.path.isabs(e["log"]) else R9 + "/pool_gpk1c/" + e["log"]
    n0 = len(dec(lg))
    w = D[n0:]
    over = [i for i, r in enumerate(w) if (r["reply"].get("think_end") != "closed" or r["reply"].get("forced_close") or float(r["reply"].get("think_tokens") or 0) > CAPT)]
    k = sum(1 for x in s["branches"] if x.get("ok") and x.get("oracle") is not None and (x.get("decisions") or [{}])[0].get("kind") == "solve")
    gn = sum(bool(v) for v in (s.get("gains") or {}).values())
    m = byid.get(k14[pid])
    res.append(dict(pid=pid, n=len(w), over=len(over), first=0 in over, k=k, gn=gn, RT=e["R_T"], m=m))
print("stage 14 states", len(S14), "read", len(res), dict(no))
print("branches (clean first decision) per window", dict(sorted(Ct(r["k"] for r in res).items())), "| gaining branches", dict(sorted(Ct(r["gn"] for r in res).items())))
print("best branch's window: a turn over the cap or on the budget in", sum(r["over"] > 0 for r in res), "| the first turn", sum(r["first"] for r in res), "| R_T with none", q([r["RT"] for r in res if not r["over"]]), "| R_T with one or more", q([r["RT"] for r in res if r["over"]]))
for lab, f in (("no turn over", lambda r: not r["over"]), ("a turn over", lambda r: r["over"])):
    z = [r for r in res if f(r)]
    mm = [r for r in z if r["m"]]
    print(" ", lab, len(z), "in pool_mpr1", len(mm), "| best chain at least R_T", sum(max(g["R"] for g in r["m"]["chain"]) >= r["RT"] - 1e-6 for r in mm),
          "| R_T", q([r["RT"] for r in mm]), "| best chain", q([max(g["R"] for g in r["m"]["chain"]) for r in mm]))
# verbatim 27B chains of mpr1: entry at the start of the stored window or after some of its turns
sb = {}
def start_of(log):
    if log not in sb:
        rd, base = os.path.dirname(log), os.path.basename(log)
        sb[log] = None
        for f in glob.glob(rd + "/stage_*.json"):
            s = json.load(open(f))
            if any(os.path.basename(b.get("log") or "-") == base for b in s["branches"]):
                b = next(b for b in s["branches"] if os.path.basename(b.get("log") or "-") == base)
                sb[log] = len(dec(log)) - len(b.get("decisions") or [])
                break
    return sb[log]
C3 = collections.defaultdict(Ct)
for gid, (e, g) in G2.items():
    if g["writer"] == "27b" and gid in cand:
        c = cand[gid]
        s0 = start_of(c["log"])
        C3[e["cell"]]["unknown" if s0 is None else "window start" if c["upto0"] == s0 else "after the window's start" if c["upto0"] > s0 else "before"] += 1
print("27B verbatim chains, entry:", {k: dict(v) for k, v in C3.items()})
seqs = collections.defaultdict(list)
for gid, (e, g) in G2.items():
    if g["writer"] == "flash": seqs[cand[gid]["log"]].append(tuple(cand[gid]["ts"]))
F3 = collections.defaultdict(Ct)
for gid, (e, g) in G2.items():
    if g["writer"] == "flash":
        ts = tuple(cand[gid]["ts"])
        F3[e["cell"]]["suffix of a longer pool chain" if any(len(x) > len(ts) and x[-len(ts):] == ts for x in seqs[cand[gid]["log"]]) else "not a suffix"] += 1
print("Flash chains:", {k: dict(v) for k, v in F3.items()})
print("start value of the visited states: stage 14 updates 1-6", q([e["sv"] for e, r in vis14(1, 6)]), "| mpr1", q([byid[r["pid"]]["sv"] for r in r4]))
sh = []
for m in M:
    on = collections.defaultdict(list)
    for t in m["trajectories"]:
        if t.get("half") == "bridge" and t.get("guided") is None and t["cell"] == "T4|improve": on[t["prefix_id"]].append(t)
    sh += [sum(t["G"] > 0 for t in v) / len(v) for v in on.values()]
print("sibling share with G > 0: mpr1", round(st.mean(sh), 3))
tr = [t for t in Tn.values() if t["cell"] == "T4|improve" and not t["src"].startswith("flash")]
print("27B T4|improve chain turns by reason", dict(Ct(str(t["why"]) for t in tr)))
