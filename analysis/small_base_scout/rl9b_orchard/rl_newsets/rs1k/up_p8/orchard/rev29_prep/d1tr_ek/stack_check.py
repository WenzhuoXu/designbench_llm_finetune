"""stack_check.py PROBLEMS OUT: dopt.solver_check.check_record on every problem, 9 at a time. A record passes when the text is equal and every differing field is
NaN on both sides or within the check's own tolerance (solver_check.py compares NaN with NaN as different; Alfio_RAFFC stores two NaN slew rates at design 0)."""
import json
import math
import sys
from multiprocessing import Pool

from dopt.solver_check import REL_TOL, _rel, check_record, diff, _is_timing, _reference
from dopt.families import load_env


def nan(x):
    return isinstance(x, float) and math.isnan(x)


def one(rec):
    try:
        env = load_env(rec)
        res = env.solve(rec["design0"])
        ref, text = _reference(rec)
        d = [x for x in diff(ref, res.to_json()) if not _is_timing(x[0]) and not (nan(x[1]) and nan(x[2]))]
        rel = max((_rel(a, b) for _, a, b in d), default=0.0)
        ok = (text is None or env.render(res) == text) and rel <= REL_TOL
        return {"problem_id": rec["problem_id"], "ok": bool(ok), "n_diff": len(d), "max_rel_diff": rel}
    except Exception as e:                                  # noqa: BLE001
        return {"problem_id": rec.get("problem_id"), "ok": False, "error": repr(e)[:300]}


if __name__ == "__main__":
    recs = [json.loads(x) for x in open(sys.argv[1], encoding="utf-8") if x.strip()]
    with Pool(min(9, len(recs))) as p:
        rows = p.map(one, recs, chunksize=1)
    json.dump(rows, open(sys.argv[2], "w"), indent=1)
    print(sum(r["ok"] for r in rows), "of", len(rows), "problems reproduce;", [r for r in rows if not r["ok"]])
    sys.exit(0 if all(r["ok"] for r in rows) else 1)
