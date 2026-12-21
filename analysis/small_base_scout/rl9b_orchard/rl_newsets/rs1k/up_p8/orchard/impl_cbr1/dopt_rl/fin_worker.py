"""t4d1 / pkb1: the finisher child of one harness worker (dopt_rl/t4val.py, dopt_rl/t3val.py). JSON lines on stdin /
stdout, one finish at a time.

Scope: method and data only.

DOPT_FIN_FAM selects the kit (pkb1; unset = T4, impl_t4d1's behaviour unchanged):
  T4  the stdeval session's kit unchanged (fin_t4d1.py -> fin_t4.py and the harness's dopt.families.t4_thermal_r2) from
      DOPT_T4D1_KIT; DOPT_T4D1_FIN_SITE (optional) holds quadprog for this python, on this process's path only.
      answer {"ok": true, "res": {objective, source, iterate, residual, chi, writeout, solves, stop, start, backend, cpu_s}}
  T3  fin_t3f.finish(rec, design, "radii") from DOPT_PKB1_T3_KIT (fin_t3.py puts the kit's fin_bundle/harness first on
      sys.path); objective = the format-written mass when that design is feasible, else None.
      answer {"ok": true, "res": {objective, end, end_failure, stop, evals, start, residual: None, cpu_s}}
      (cbr1, 12-21: end_failure = the continuous end point's solve failure, read by pkval.t3_cont)
request  {"rec": problem record, "design": a raw-feasible design of it}; {"ok": false, "error"} on an exception.
"""
import json
import os
import sys
import time
import traceback


def _t4(FD, req):
    o = FD.finish(req["rec"], req["design"])
    ret, res = o.get("ret") or {}, o.get("residual") or {}
    st = o.get("start")
    return {"objective": ret.get("objective") if ret.get("feasible") else None, "source": ret.get("source"),
            "iterate": ret.get("iterate"), "residual": res.get("total"), "chi": res.get("chi"),
            "writeout": res.get("writeout"), "solves": (o.get("solves") or {}).get("total"),
            "stop": o.get("stop"), "start": st.get("objective") if isinstance(st, dict) else None,
            "backend": o.get("backend")}


def _t3(FF, req):
    o = FF.finish(req["rec"], req["design"], "radii")
    ef = o.get("end_format") or {}
    en = o.get("end") or {}
    st = o.get("start") or {}
    return {"objective": ef.get("objective") if (ef.get("feasible") and not ef.get("failure")) else None,
            "end": en.get("objective") if en.get("feasible") else None, "end_failure": en.get("failure"),
            "stop": o.get("stop"),
            "evals": o.get("evals"), "solves": o.get("evals"), "start": st.get("objective"), "residual": None}


def main():
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    os.dup2(2, 1)                           # solver output never reaches the protocol stream
    sys.stdout = sys.stderr
    fam = os.environ.get("DOPT_FIN_FAM", "T4")
    if fam == "T3":
        for p in (os.environ.get("DOPT_T4D1_FIN_SITE"), os.environ.get("DOPT_PKB1_T3_KIT")):
            if p:
                sys.path.insert(0, p)
        import fin_t3f as MOD
        run = _t3
    else:
        for p in (os.environ.get("DOPT_T4D1_FIN_SITE"), os.environ.get("DOPT_T4D1_KIT")):
            if p:
                sys.path.insert(0, p)
        import fin_t4d1 as MOD
        run = _t4
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        t = time.process_time()
        try:
            req = json.loads(raw.decode("utf-8"))
            res = run(MOD, req)
            res["cpu_s"] = time.process_time() - t
            msg = {"ok": True, "res": res}
        except Exception:                   # noqa: BLE001
            msg = {"ok": False, "error": traceback.format_exc()[-2000:]}
        out.write(json.dumps(msg, default=float) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
