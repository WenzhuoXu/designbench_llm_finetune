"""Task 6.3: structural comparison of the 101 LOADBench op-amps with the AnalogGym amplifiers (4 held-out, 9 training circuits), netlists only.
Full:    devices (nmos, pmos, C, R, I) and nets as a graph, drain and source interchangeable, bulk ignored, parallel equal devices merged, pins fixed (in+ / in- may swap).
Signal:  bias removed. Nets the input cannot reach are AC ground; a transistor with grounded gate and a signal at its source is a cascode (source and drain net merged);
         grounded gate and source = current source (dropped); the input pair's tail net is AC ground. What stays: transconductors (gate, drain), mirrors (gate = drain),
         C and R between signal nets. Compared exactly, and with nmos / pmos ignored (a complementary amplifier has the same small-signal structure).
argv: ANALOGGYM_DIR LOADBENCH_DIR"""
import glob, os, re, sys
from collections import defaultdict
import networkx as nx
from networkx.algorithms.isomorphism import categorical_node_match, categorical_edge_match
AG, LB = sys.argv[1:3]
HELD = ("Fan_SMC", "Peng_ACBC", "Peng_IAC", "Sau_CFCC")
TRAIN = ("Alfio_RAFFC", "HoiLee_AFFC", "Leung_DFCFC1", "Leung_DFCFC2", "Leung_NMCF", "Leung_NMCNR", "Qu2017_AZC", "Ramos_PFC", "Yan_AZ")
def parse(path):
    dev, pins = [], None; t = open(path, errors="replace").read().replace("\r", ""); t = re.sub(r"\n\+", " ", t); on = False
    for l in t.split("\n"):
        w = l.split()
        if not w or w[0].startswith("*"): continue
        k = w[0].lower()
        if k == ".subckt" and pins is None: pins = [x.lower() for x in w[2:]]; on = True; continue
        if k == ".ends": on = False; continue
        if not on: continue
        n = [x.lower() for x in w]
        m = re.search(r"sky130_fd_pr__([np])fet", l.lower())
        if m: dev.append((m.group(1).upper(), n[1], n[2], n[3]))
        elif k[0] in "cr": dev.append((k[0].upper(), n[1], n[2]))
        elif k[0] == "i": dev.append(("I", n[1], n[2]))
        else: raise SystemExit("%s: %s" % (path, l[:80]))
    role = {}
    for p in pins:
        role[p] = {"gnda": "VSS", "sourcenmos": "VSS", "vdda": "VDD", "sourcepmos": "VDD", "vinn": "IN", "vinp": "IN", "in1": "IN", "in2": "IN", "vout": "OUT", "out": "OUT", "ibias": "IB"}[p]
    return dev, role
def graph(dev, role):
    G = nx.Graph(); seen = set()
    for d in dev:
        key = (d[0], d[2], frozenset((d[1], d[3]))) if d[0] in "NP" else (d[0], frozenset(d[1:]))
        if key in seen or (d[0] in "NP" and d[1] == d[3]) or (d[0] in "CRI" and d[1] == d[2]): continue
        seen.add(key); i = "D%d" % len(seen); G.add_node(i, k=d[0])
        for t, n in (zip("sgs", d[1:]) if d[0] in "NP" else zip("tt", d[1:])):
            n = "n:" + n; G.add_node(n, k=role.get(n[2:], "net"))
            if G.has_edge(i, n): G[i][n]["t"] = "".join(sorted(set(G[i][n]["t"]) | {t}))
            else: G.add_edge(i, n, t=t)
    return G
def signal(dev, role):
    SUP = {n for n, r in role.items() if r in ("VSS", "VDD")}; IN = {n for n, r in role.items() if r == "IN"}
    fet = [d for d in dev if d[0] in "NP" and d[1] != d[3]]; pas = [d for d in dev if d[0] in "CR"]
    # orient: the terminal nearer the rail of the device's type is the source; AnalogGym and LOADBench both write drain gate source
    tail = set()
    for n in {d[3] for d in fet if d[2] in IN}:
        if {d[2] for d in fet if d[3] == n and d[2] in IN} == IN: tail.add(n)
    sig = set(IN); ch = True
    while ch:
        ch = False
        for t, d, g, s in fet:
            if (g in sig or (s in sig and s not in tail)) and d not in SUP and d not in sig: sig.add(d); ch = True
            if g in sig and s not in SUP and s not in tail and s not in sig: sig.add(s); ch = True      # degenerated or follower source
        for p in pas:
            if p[0] == "R" or True:
                a, b = p[1:]
                for x, y in ((a, b), (b, a)):
                    if x in sig and y not in SUP and y not in sig: sig.add(y); ch = True
    sig -= tail; rep = {}
    def f(n):
        if n not in sig: return "0"
        while rep.get(n, n) != n: n = rep[n]
        return n
    for t, d, g, s in fet:                       # cascodes
        if g not in sig and s in sig and d in sig:
            a, b = f(s), f(d)
            if a != b:
                if role.get(a) in ("IN", "OUT"): a, b = b, a
                rep[a] = b
    G = nx.Graph(); G.add_node("n:0", k="AC0"); seen = set()
    def net(n):
        q = "n:" + n; G.add_node(q, k="AC0" if n == "0" else role.get(n, "net")); return q
    for t, d, g, s in fet:
        if g not in sig: continue
        key = (t, f(d), f(g), f(s))
        if key in seen or key[1] == key[3]: continue
        seen.add(key); i = "D%d" % len(seen); G.add_node(i, k=t)
        for lab, n in zip("dgs", key[1:]):
            q = net(n)
            if G.has_edge(i, q): G[i][q]["t"] = "".join(sorted(G[i][q]["t"] + lab))
            else: G.add_edge(i, q, t=lab)
    for p in pas:
        a, b = f(p[1]), f(p[2]); key = (p[0], frozenset((a, b)))
        if a == b or key in seen: continue
        seen.add(key); i = "D%d" % len(seen); G.add_node(i, k=p[0]); G.add_edge(i, net(a), t="t"); G.add_edge(i, net(b), t="t")
    return G, seen
def nofet(G):
    H = G.copy()
    for n, a in H.nodes(data=True):
        if a["k"] in ("N", "P"): a["k"] = "M"
    return H
nm, em = categorical_node_match("k", None), categorical_edge_match("t", None)
def iso(A, B):
    if sorted(a for _, a in A.nodes(data="k")) != sorted(a for _, a in B.nodes(data="k")) or A.number_of_edges() != B.number_of_edges(): return False
    return nx.is_isomorphic(A, B, node_match=nm, edge_match=em)
C = {}
for a in HELD + TRAIN: C[a] = parse("%s/%s_Pin_3" % (AG, a))
L = {}
for d in sorted(glob.glob(LB + "/AllCombinedTestbenches/*.cir")): L[os.path.basename(d)[:-4]] = parse(d)
cls = {}
for k in ("OneStageOpAmps", "SymmetricalOpAmps", "TwoStageOpAmps", "ThreeStageOpAmps"):
    for x in os.listdir(LB + "/" + k): cls[x] = k[:-6]
F = {n: graph(*v) for n, v in {**C, **L}.items()}; S = {}; T = {}
for n, v in {**C, **L}.items(): S[n], T[n] = signal(*v)
Sx = {n: nofet(g) for n, g in S.items()}
def descr(n): return "transistors %d, C %d, R %d | signal: gm %d, C %s" % (sum(d[0] in "NP" for d in ({**C, **L}[n][0])), sum(d[0] == "C" for d in {**C, **L}[n][0]), sum(d[0] == "R" for d in {**C, **L}[n][0]),
    sum(k[0] in "NP" for k in T[n]), "; ".join("-".join(sorted(k[1])) for k in T[n] if k[0] == "C"))
print("## AnalogGym"); [print(n, "held-out" if n in HELD else "training", "|", descr(n)) for n in C]
print("## LOADBench classes", {k: sum(v == k for v in cls.values()) for k in set(cls.values())}, "netlists", len(L), "without class", [n for n in L if n not in cls])
for k in ("ThreeStage",): [print(n, "|", descr(n)) for n in L if cls.get(n) == k]
for nm_, D in (("full", F), ("signal path", S), ("signal path, nmos/pmos ignored", Sx)):
    for grp, G in (("held-out", HELD), ("training", TRAIN)):
        hit = [(l, a) for l in L for a in G if iso(D[l], D[a])]; print("##", nm_, "LOADBench =", grp, ":", hit or "none")
    rep_ = []
    for l in L:
        for c in rep_:
            if iso(D[l], D[c[0]]): c.append(l); break
        else: rep_.append([l])
    print("   distinct LOADBench structures:", len(rep_), "by class", {k: sum(cls.get(c[0]) == k for c in rep_) for k in set(cls.values())})
    print("   AnalogGym circuits equal to each other:", [(a, b) for i, a in enumerate(C) for b in list(C)[i + 1:] if iso(D[a], D[b])] or "none")
# nearest: without passives (gm skeleton)
def skel(G):
    H = G.copy(); H.remove_nodes_from([n for n, a in G.nodes(data="k") if a in ("C", "R")]); H.remove_nodes_from([n for n in list(H) if H.degree(n) == 0]); return H
K = {n: skel(g) for n, g in Sx.items()}
print("## transconductor skeleton (no C, R; nmos/pmos ignored)")
for a in C: print(a, ":", [l for l in L if iso(K[l], K[a])] or "none", "| AnalogGym:", [b for b in C if b != a and iso(K[a], K[b])] or "none")
