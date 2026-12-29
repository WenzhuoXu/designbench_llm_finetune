"""gst18 (path stage 18, 12-29; review_20261227/VETTED_FINDINGS.md, T1s items): the T1s family of t1s_env.py with its printout changed. Importing this
module registers it as family "T1s" in place of t1s_env.T1sEnv. The solve, the limits, the verdict and the edits are t1s_env.py's.

  calls        the start records state 8 calls (budget_B 8, the chain's limit; pool_t1s8)
  op table     one row per transistor: the DC bench's, under the netlist's instance name (X1_DC_1.MM14 -> X1.MM14, XDUT_DC.MM0 -> X0.MM0); the
               evaluator returns one copy per bench (ACM, ADM, DC, PSRRN, PSRRP)
  CMRR, PSRR   as T1pub prints them: gain of the disturbance in dB, negative = rejected (SLIC reports the rejection, positive)
  no crossing  a stable response without a 0 dB crossing is printed as such in the one-line summary of an older design too
"""
from __future__ import annotations

import re

from dopt.env import Result
from dopt.families import register
from dopt_rl import t1s_env as T

BENCH = re.compile(r"^X(DUT|\d+)_(ACM|ADM|DC|PSRRN|PSRRP)(?:_\d+)?\.(.+)$")
REJ = re.compile(r"\b(CMRR|PSRR\+|PSRR-) (-?)(\d\S*) dB")


def op_rows(rows: list) -> list:
    out = []
    for r in rows:
        m = BENCH.match(str(r[0]))
        if m is None:
            out.append(r)
        elif m.group(2) == "DC":
            out.append(["X%s.%s" % ("0" if m.group(1) == "DUT" else m.group(1), m.group(3))] + list(r[1:]))
    return out


def signed(line: str) -> str:
    return REJ.sub(lambda m: "%s %s%s dB" % (m.group(1), "" if m.group(2) or float(m.group(3)) == 0.0 else "-", m.group(3)), line)


class T1s8Env(T.T1sEnv):

    def render(self, res: Result) -> str:
        n = dict((res.diagnostics or {}).get("native") or {})
        n["op"] = op_rows(n.get("op") or [])
        n["extra_lines"] = [signed(x) for x in n.get("extra_lines") or []]
        return super().render(Result(res.objective, res.constraints, res.feasible, dict(res.diagnostics or {}, native=n), res.failure, res.solver_seconds))

    def summary_note(self, res: Result, name: str) -> str:
        why = (((res.diagnostics or {}).get("native") or {}).get("not_counted") or {}).get(name, "")
        return " (stable, no 0 dB crossing)" if "no 0 dB crossing" in why else ""


register("T1s", T1s8Env)
