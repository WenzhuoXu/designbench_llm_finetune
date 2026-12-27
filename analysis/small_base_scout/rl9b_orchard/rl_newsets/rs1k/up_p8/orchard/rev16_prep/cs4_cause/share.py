"""share.py: supervised tokens of each corpus by family, phase and writer; training steps and rows."""
import collections, glob, json
from c3 import w
T = collections.defaultdict(collections.Counter); N = collections.defaultdict(collections.Counter); A = collections.Counter()
for f in sorted(glob.glob("x/*")):
    n = f.split("/")[-1].split(".")[0]
    for l in open(f):
        r = json.loads(l)
        k = (r["fam"], w(r)); T[k][n] += r["sup"]; N[k][n] += 1; A[n] += r["sup"]
print("#share", dict(A))
for k in sorted(T): print("#share", k, {n: (N[k][n], round(T[k][n] / 1e6, 2), round(T[k][n] / A[n], 3)) for n in ("cs3", "s8", "cs4") if N[k][n]})
for f in sorted({k[0] for k in T}): print("#share total", f, {n: round(sum(T[k][n] for k in T if k[0] == f) / 1e6, 2) for n in ("cs3", "s8", "cs4")}, {n: round(sum(T[k][n] for k in T if k[0] == f) / A[n], 3) for n in ("cs3", "s8", "cs4")})
