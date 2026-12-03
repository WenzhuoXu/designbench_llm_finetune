"""Solve design0 of one problem record per family (or per family x source) with
the solvers of the current host and compare with the reading stored in the record,
which was made on trace. Exact comparison: every field of Result.to_json() and the
rendered text.

  python -m dopt.solver_check FILE [FILE ...] [--per source] [--out check.json]

Exit status 0 when every checked record reproduces exactly.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

from .families import load_env


def _flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _flat(v, f"{p}.{k}" if p else str(k))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _flat(v, f"{p}[{i}]")
    else:
        yield p, x


def diff(a, b):
    fa, fb = dict(_flat(a)), dict(_flat(b))
    return [(k, fa.get(k, "<missing>"), fb.get(k, "<missing>"))
            for k in sorted(set(fa) | set(fb)) if fa.get(k, "<missing>") != fb.get(k, "<missing>")]


def _src(rec):
    s = rec.get("source")
    return s.get("name") if isinstance(s, dict) else s


def _reference(rec):
    r0 = rec.get("reading0")
    if isinstance(r0, dict) and "result" in r0:
        return r0["result"], r0.get("text", rec.get("reading0_text"))
    return r0, rec.get("reading0_text")


def check_record(rec) -> dict:
    env = load_env(rec)
    t0 = time.time()
    res = env.solve(rec["design0"])
    dt = time.time() - t0
    ref, ref_text = _reference(rec)
    got = res.to_json()
    d = diff(ref, got)
    text_equal = None if ref_text is None else (env.render(res) == ref_text)
    return {"problem_id": rec["problem_id"], "family": rec["family"], "source": _src(rec),
            "exact": (not d) and text_equal is not False, "text_equal": text_equal,
            "n_diff": len(d), "diff": [list(x) for x in d[:12]], "solve_s": round(dt, 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--per", choices=["family", "source"], default="family")
    ap.add_argument("--n", type=int, default=1, help="records per group")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    seen, rows = {}, []
    for f in a.files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = (rec["family"],) if a.per == "family" else (rec["family"], _src(rec))
                if seen.get(key, 0) >= a.n:
                    continue
                seen[key] = seen.get(key, 0) + 1
                try:
                    row = check_record(rec)
                except Exception as e:                      # report and continue
                    row = {"problem_id": rec.get("problem_id"), "family": rec.get("family"),
                           "source": _src(rec), "exact": False, "error": f"{type(e).__name__}: {e}"}
                rows.append(row)
                print(json.dumps(row), flush=True)
    out = {"host": platform.node(), "machine": platform.machine(), "python": sys.version.split()[0],
           "solvers": {k: os.environ.get(k) for k in ("DOPT_SOLVERS", "DOPT_NGSPICE", "DOPT_XFOIL", "DOPT_PDK")},
           "n": len(rows), "n_exact": sum(r["exact"] for r in rows), "rows": rows}
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
    print(json.dumps({k: out[k] for k in ("host", "n", "n_exact")}))
    return 0 if out["n_exact"] == out["n"] else 1


if __name__ == "__main__":
    sys.exit(main())
