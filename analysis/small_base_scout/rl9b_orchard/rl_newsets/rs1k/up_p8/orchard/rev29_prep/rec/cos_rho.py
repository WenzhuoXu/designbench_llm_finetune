"""Macro-step cosine expected when a share rho of every update's gradient energy is one fixed direction and the rest is independent between updates
(Adam momentum .9, second moment constant), next to the measured one. usage: python3 cos_rho.py gram.json"""
import json, math, sys
b1 = 0.9
def null(T):
    c = [[0.0] * (T + 1) for _ in range(T + 1)]
    for t in range(1, T + 1):
        for s in range(1, T + 1): c[t][s] = c[t - 1][s] + ((1 - b1) / (1 - b1 ** t) * b1 ** (t - s) if s <= t else 0.0)
    return c
def ip(x, y): return sum(a * b for a, b in zip(x, y))
D = json.load(open(sys.argv[1])); R = (0.0, 0.0025, 0.005, 0.01, 0.02)
print("stage from mid to | measured |", " ".join("rho=%g" % r for r in R))
for st, cuts in (("rs1k2", (0, 8, 17)), ("pkb1", (0, 8, 17)), ("fcr1", (0, 8, 17)), ("t4d1p", (0, 18, 36)), ("t4d1c", (0, 17, 38)), ("mpr1", (0, 36, 72)), ("tlc17b", (0, 28, 56)), ("tlc17b", (28, 56, 84)), ("tlc17b", (56, 84, 112)), ("tlc17b", (0, 56, 112))):
    v = D[st]; S = v["steps"]; G = v["G"]; N = null(cuts[2]); a, b, d = cuts
    g = lambda i, j: 0.0 if 0 in (i, j) else G[S.index(i)][S.index(j)]
    s = lambda p, q, r, t: g(q, t) - g(q, r) - g(p, t) + g(p, r)
    m = s(a, b, b, d) / math.sqrt(s(a, b, a, b) * s(b, d, b, d))
    x = [p - q for p, q in zip(N[b], N[a])]; y = [p - q for p, q in zip(N[d], N[b])]; o = []
    for r in R:
        e = lambda u, w: (1 - r) * ip(u, w) + r * sum(u) * sum(w)
        o.append("%.3f" % (e(x, y) / math.sqrt(e(x, x) * e(y, y))))
    print(st, *cuts, "| %.3f |" % m, " ".join(o))
