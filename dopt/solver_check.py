"""Solve design0 of one problem record per family (or per family x source) with
the solvers of the current host and compare with the reading stored in the record,
which was made on trace. Reported per record: bitwise equality of every field of
Result.to_json() (wall-clock timing fields excluded), the largest relative numeric
difference, and equality of the rendered text. A record passes when the text is
identical and every number agrees to 1e-9 relative (the replay tolerance): T3/T4
readings differ in the last bits between CPU types (trace's own AMD and Intel
nodes), not between the bundle and trace's env on one CPU.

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


def _cpu() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _src(rec):
    s = rec.get("source")
    return s.get("name") if isinstance(s, dict) else s


def _reference(rec):
    r0 = rec.get("reading0")
    if isinstance(r0, dict) and "result" in r0:
        return r0["result"], r0.get("text", rec.get("reading0_text"))
    return r0, rec.get("reading0_text")


TIMING = ("solver_seconds", "solve_seconds", "wall_s", "seconds")
REL_TOL = 1e-9          # the replay verifier's tolerance


def _is_timing(path: str) -> bool:
    leaf = path.rsplit(".", 1)[-1].split("[", 1)[0]
    return leaf in TIMING or leaf.endswith("_seconds")


def _rel(a, b) -> float:
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return float("inf")
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def check_record(rec) -> dict:
    """bitwise: every field equal (wall-clock timing fields excluded); agree: rendered text equal and
    every numeric field within REL_TOL relative (non-numeric fields equal)."""
    env = load_env(rec)
    t0 = time.time()
    res = env.solve(rec["design0"])
    dt = time.time() - t0
    ref, ref_text = _reference(rec)
    got = res.to_json()
    d = [x for x in diff(ref, got) if not _is_timing(x[0])]
    max_rel = max((_rel(a, b) for _, a, b in d), default=0.0)
    text_equal = None if ref_text is None else (env.render(res) == ref_text)
    return {"problem_id": rec["problem_id"], "family": rec["family"], "source": _src(rec),
            "bitwise": not d, "max_rel_diff": max_rel, "text_equal": text_equal,
            "exact": text_equal is not False and max_rel <= REL_TOL,
            "n_diff": len(d), "diff": [list(x) for x in d[:6]], "solve_s": round(dt, 3)}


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
           "n": len(rows), "n_exact": sum(r["exact"] for r in rows),
           "n_bitwise": sum(bool(r.get("bitwise")) for r in rows),
           "max_rel_diff": max((r.get("max_rel_diff", float("inf")) for r in rows), default=0.0),
           "cpu": _cpu(), "rows": rows}
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
    print(json.dumps({k: out[k] for k in ("host", "cpu", "n", "n_exact", "n_bitwise", "max_rel_diff")}))
    return 0 if out["n_exact"] == out["n"] else 1


if __name__ == "__main__":
    sys.exit(main())
