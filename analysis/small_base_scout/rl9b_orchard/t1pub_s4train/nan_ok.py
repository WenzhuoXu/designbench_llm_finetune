"""Accepts a dopt.solver_check result whose every row is bitwise, or text-equal with each differing field NaN in both
readings (NaN != NaN in the comparison; T1pub_Alfio_RAFFC design0 has NaN slew rates). Exit 0 = accepted.
  python nan_ok.py CHECK_JSON"""
import json, math, sys
c = json.load(open(sys.argv[1]))
isnan = lambda x: isinstance(x, float) and math.isnan(x)
ok = bool(c["rows"]) and all(r["bitwise"] or (r["text_equal"] and r["diff"] and all(isnan(a) and isnan(b) for _, a, b in r["diff"]))
                             for r in c["rows"])
print("nan_ok:", ok, [(r["problem_id"], r["bitwise"], r["n_diff"]) for r in c["rows"]], file=sys.stderr)
sys.exit(0 if ok else 1)
