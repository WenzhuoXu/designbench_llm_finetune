"""t4d1: the finisher child of one harness worker (dopt_rl/t4val.py). JSON lines on stdin / stdout, one finish at a time.

Scope: method and data only.

Imports the stdeval session's kit unchanged (fin_t4d1.py -> fin_t4.py and the harness's dopt.families.t4_thermal_r2) from
DOPT_T4D1_KIT; DOPT_T4D1_FIN_SITE (optional) is a directory that holds quadprog for this python (fin_t4's QP step), put
on this process's path only, so the harness worker's own modules and numerics are untouched.
request  {"rec": problem record, "design": a raw-feasible design of it}
answer   {"ok": true, "res": {objective, source, iterate, residual, chi, writeout, solves, stop, start, backend, cpu_s}}
         objective None when the finisher returned no design (fin_t4's refusal: `stop` says why); {"ok": false, "error"}.
"""
import json
import os
import sys
import time
import traceback


def main():
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    os.dup2(2, 1)                           # solver output never reaches the protocol stream
    sys.stdout = sys.stderr
    for p in (os.environ.get("DOPT_T4D1_FIN_SITE"), os.environ.get("DOPT_T4D1_KIT")):
        if p:
            sys.path.insert(0, p)
    import fin_t4d1 as FD
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        t = time.process_time()
        try:
            req = json.loads(raw.decode("utf-8"))
            o = FD.finish(req["rec"], req["design"])
            ret, res = o.get("ret") or {}, o.get("residual") or {}
            st = o.get("start")
            msg = {"ok": True, "res": {
                "objective": ret.get("objective") if ret.get("feasible") else None, "source": ret.get("source"),
                "iterate": ret.get("iterate"), "residual": res.get("total"), "chi": res.get("chi"),
                "writeout": res.get("writeout"), "solves": (o.get("solves") or {}).get("total"),
                "stop": o.get("stop"), "start": st.get("objective") if isinstance(st, dict) else None,
                "backend": o.get("backend"),
                "cpu_s": time.process_time() - t}}
        except Exception:                   # noqa: BLE001
            msg = {"ok": False, "error": traceback.format_exc()[-2000:]}
        out.write(json.dumps(msg, default=float) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
