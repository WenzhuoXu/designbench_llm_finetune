"""T1pub design0 check on Orchard (coordinator 12-13: "design0 readings matched to the records as on drc, NaN-vs-NaN and the
transient line aside"). Reads a dopt.solver_check result (every train record's design0 re-solved against its reading0,
timing fields excluded) and accepts a row when it is bitwise, or when every differing field is listed (n_diff <= 6) and
each is NaN in both readings or a transient diagnostic (path containing "tran"); a rendered-text difference is then a
function of those fields only. Exit 0 = every row accepted and the row count is N.
  python t1c_d0_ok.py CHECK_JSON N"""
import json
import math
import sys

c = json.load(open(sys.argv[1]))
n_want = int(sys.argv[2])
isnan = lambda x: isinstance(x, float) and math.isnan(x)


def kind(r):
    if r.get("error"):
        return "error"
    if r["bitwise"]:
        return "bitwise"
    if r["n_diff"] > len(r["diff"]):
        return "unlisted"
    if all(isnan(a) and isnan(b) for _, a, b in r["diff"]):
        return "nan"
    if all((isnan(a) and isnan(b)) or "tran" in str(p).lower() for p, a, b in r["diff"]):
        return "nan_or_transient"
    return "differs"


ks = [kind(r) for r in c["rows"]]
for r, k in zip(c["rows"], ks):
    print(r.get("problem_id"), k, "text_equal", r.get("text_equal"), "n_diff", r.get("n_diff"), (r.get("diff") or [])[:3],
          "solve_s", r.get("solve_s"), r.get("error", ""))
ok = len(ks) == n_want and all(k in ("bitwise", "nan", "nan_or_transient") for k in ks)
print("design0 check:", {k: ks.count(k) for k in sorted(set(ks))}, "of", len(ks), "->", "ok" if ok else "FAILED")
sys.exit(0 if ok else 1)
