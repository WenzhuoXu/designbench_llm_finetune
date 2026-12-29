"""From gram.json: |dW_t|^2, |dW_t|^2/t, cosines between consecutive checkpoint differences, and the same quantities when every update's gradient is
independent of the others (Adam's momentum alone, betas .9/.95, unit gradients). usage: python3 cos.py gram.json"""
import json, math, sys
b1 = 0.9
def null(T):   # coefficient of gradient s in the displacement after t steps, second moment constant
    c = [[0.0] * (T + 1) for _ in range(T + 1)]
    for t in range(1, T + 1):
        for s in range(1, T + 1):
            c[t][s] = c[t - 1][s] + ((1 - b1) / (1 - b1 ** t) * b1 ** (t - s) if s <= t else 0.0)
    return c
def ip(x, y): return sum(a * b for a, b in zip(x, y))
for st, v in json.load(open(sys.argv[1])).items():
    S = v["steps"]; G = v["G"]; GB = v["GB"]; n = len(S); N = null(max(S))
    print("##", st, "steps", S)
    print("t | |dW| | |dW|^2/t x1e3 | growth against the first stored step: measured, independent | |B|")
    for i, s in enumerate(S):
        print(s, "|", round(math.sqrt(G[i][i]), 4), "|", round(1e3 * G[i][i] / s, 3), "|", round(G[i][i] / G[0][0], 2), round(ip(N[s], N[s]) / ip(N[S[0]], N[S[0]]), 2), "|", round(math.sqrt(GB[i][i]), 4))
    fit = [(math.log(s), math.log(G[i][i])) for i, s in enumerate(S)]
    mx = sum(a for a, _ in fit) / n; my = sum(b for _, b in fit) / n
    print("exponent p of |dW|^2 ~ t^p:", round(sum((a - mx) * (b - my) for a, b in fit) / sum((a - mx) ** 2 for a, _ in fit), 3))
    def seg(M, a, b, c, d):   # <W_b - W_a, W_d - W_c>, index -1 = start (0)
        g = lambda i, j: 0.0 if i < 0 or j < 0 else M[i][j]
        return g(b, d) - g(b, c) - g(a, d) + g(a, c)
    def line(sel):
        out = []
        for k in range(len(sel) - 2):
            a, b, d = sel[k], sel[k + 1], sel[k + 2]
            r = []
            for M in (G, GB): r.append(seg(M, a, b, b, d) / math.sqrt(seg(M, a, b, a, b) * seg(M, b, d, b, d)))
            w = lambda i: N[S[i]] if i >= 0 else N[0]
            x = [p - q for p, q in zip(w(b), w(a))]; y = [p - q for p, q in zip(w(d), w(b))]
            f = lambda i: S[i] if i >= 0 else 0
            out.append((f(a), f(b), f(d), round(r[0], 4), round(r[1], 4), round(ip(x, y) / math.sqrt(ip(x, x) * ip(y, y)), 4)))
        return out
    print("consecutive differences (from, mid, to): cos of dW, cos of B, cos for independent gradients")
    for o in line([-1] + list(range(n))): print("  ", *o)
    want = {"tlc17b": [28, 56, 84, 112], "t4d1p": [18, 36], "t4d1c": [17, 38], "mpr1": [36, 72], "rs1k2": [8, 17], "pkb1": [8, 17], "fcr1": [8, 17]}.get(st)
    if want and all(w in S for w in want):
        print(" macro steps", want)
        for o in line([-1] + [S.index(w) for w in want]): print("  ", *o)
        ix = [-1] + [S.index(w) for w in want]
        tot = G[ix[-1]][ix[-1]]; own = sum(seg(G, a, b, a, b) for a, b in zip(ix, ix[1:]))
        print("  |dW_end|^2 / sum of the macro steps' squares:", round(tot / own, 4))
    a = {s: x for s, x in v["adam"].items() if x}
    print("repeated share:", {s: (x["optimizer_step"], round(x["r"], 4), round(x["f"], 4), None if x["share"] is None else round(x["share"], 4), "rms_grad %.4g" % x["rms_grad"]) for s, x in a.items()})
