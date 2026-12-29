import os
import sys

D = sys.argv[1]


def patch(rel, subs):
    path = os.path.join(D, rel)
    b = open(path, "rb").read()
    assert b"\r" not in b, path
    t = b.decode()
    for old, new, n in subs:
        assert t.count(old) == n, (path, t.count(old), old[:80])
        t = t.replace(old, new)
    with open(path + ".tmp", "w", newline="\n") as f:
        f.write(t)
    os.chmod(path + ".tmp", os.stat(path).st_mode)
    os.replace(path + ".tmp", path)


patch("dopt/context.py", [
    ('def _constraint_values(res) -> str:\n    """Every constraint value of a reading (solver facts, format v2 #2)."""\n',
     'def _constraint_values(res, env=None) -> str:\n    """Every constraint value of a reading (solver facts, format v2 #2). A family may add to a value what its full\n'
     '    reading prints beside it (env.summary_note: T1pub, the offset with its sign)."""\n', 1),
    ('    return (" | " + ", ".join(f"{c.name} {_val(c.value)}" for c in cs)) if cs else ""\n',
     '    note = getattr(env, "summary_note", None) or (lambda _res, _name: "")\n'
     '    return (" | " + ", ".join(f"{c.name} {_val(c.value)}{note(res, c.name)}" for c in cs)) if cs else ""\n', 1),
    ('f"{_constraint_values(n.result)}{_worst_txt(n.result)}{fail}")', 'f"{_constraint_values(n.result, ep.env)}{_worst_txt(n.result)}{fail}")', 1),
])
patch("dopt/families/t1pub_analog/env.py", [
    ('/project/community/wxu2/dopt_b1_9b/lab27/t1op/stack/agfeas', '/project/community/wxu2/dopt_b1_9b/lab27/t1opw/stack/agfeas', 1),
    ('                  "CL_pF": self.cl}\n        obj = r.get("objective")\n',
     '                  "CL_pF": self.cl}\n'
     '        if M.get("late_err") is not None:      # stage 18: stored, not printed; only a stack that measures it reports it\n'
     '            native["metrics"]["late_err"] = M["late_err"]\n'
     '        obj = r.get("objective")\n', 1),
    ('    def describe(self, d: dict) -> str:\n        P = d["params"]\n        out = ["DESIGN (W, L in um; m = multiplier)"]\n',
     '    def summary_note(self, res: Result, name: str) -> str:\n'
     '        """The one-line summary of an older design: the offset with its sign beside vos_abs, as the DC line of the full reading prints it."""\n'
     '        v = ((res.diagnostics.get("native") or {}).get("metrics") or {}).get("vos_mV")\n'
     '        return " (offset %s mV)" % _f(v, 4) if name == "vos_abs" and v is not None else ""\n\n'
     '    def describe(self, d: dict) -> str:\n        P = d["params"]\n        out = ["DESIGN (W, L in um; m = multiplier)"]\n', 1),
])
print("patched", D)
