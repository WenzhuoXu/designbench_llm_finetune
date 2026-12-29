#!/usr/bin/env python3
"""Job 3 of the 12-29 review: T1pub interface t1opc = t1opw with (1) the operating-point table's m as the number the netlist expression evaluates to and
(2) the table in the latest reading only. New files only:
  R9/harness_t1opc/dopt                      <- harness_t1opw/dopt (families/t1pub_analog/env.py and context.py changed)
  R9/t1opc_prep/heldout/T1pub_t1opc.jsonl    <- t1op_prep/heldout/T1pub_t1op.jsonl (reading0: m evaluated at design 0; interface)
The solver stack is lab27/t1opw/stack, unchanged. argv: R9"""
import json, os, re, shutil, sys
R9 = sys.argv[1]; S, D = R9 + "/harness_t1opw", R9 + "/harness_t1opc"; P = R9 + "/t1opc_prep/heldout"
assert not os.path.exists(D), D
shutil.copytree(S, D + ".tmp", ignore=shutil.ignore_patterns("__pycache__"))

def patch(path, subs):
    t = open(path, "rb").read().decode(); assert "\r" not in t, path
    for old, new in subs:
        assert t.count(old) == 1, (path, t.count(old), old[:90]); t = t.replace(old, new)
    with open(path + ".n", "w", newline="\n") as f: f.write(t)
    os.chmod(path + ".n", os.stat(path).st_mode); os.replace(path + ".n", path); print("patched", path)

patch(D + ".tmp/dopt/families/t1pub_analog/env.py", [
 ('def op_table(A: dict, dev_of: Dict[str, str], text: str) -> List[str]:\n',
  'def m_value(expr: str, P: Dict[str, float]) -> str:\n'
  '    """The number a multiplier expression of the netlist (a product of integers and parameters) has in a design."""\n'
  '    v = 1.0\n'
  '    for f in expr.split("*"):\n'
  '        f = f.strip()\n'
  '        v *= float(P[f]) if f in P else float(f)\n'
  '    assert v == int(v), (expr, v)\n'
  '    return "%d" % v\n\n\n'
  'def op_table(A: dict, dev_of: Dict[str, str], text: str, P: Dict[str, float]) -> List[str]:\n'),
 ('and the multiplier expression of the netlist. A value', 'and the multiplier the netlist gives it in this design (t1opc). A value'),
 ('        rows.append("%-5s %-14s m=%-26s id=', '        rows.append("%-5s %-14s m=%-4s id='),
 ('            x, inst[x][0], inst[x][1], c(d, "id"', '            x, inst[x][0], m_value(inst[x][1], P), c(d, "id"'),
 ('op_table(self.A, self.dev_of, r.get("op_text") or "")', 'op_table(self.A, self.dev_of, r.get("op_text") or "", self.net_params(d))'),
 ('    def summary_note(self, res: Result, name: str) -> str:\n',
  '    def older_reading(self, text: str) -> str:\n'
  '        """A full reading that is not the latest one: the same text without the operating-point table (t1opc)."""\n'
  '        out, skip = [], False\n'
  '        for l in text.split("\\n"):\n'
  '            if l.startswith("OPERATING POINT"):\n'
  '                skip = True\n'
  '            elif not (skip and l.startswith("  ")):\n'
  '                skip = False\n'
  '                out.append(l)\n'
  '        return "\\n".join(out)\n\n'
  '    def summary_note(self, res: Result, name: str) -> str:\n'),
])
patch(D + ".tmp/dopt/context.py", [
 ('def _node_block(ep, n, label: str) -> str:\n    return f"{label}\\n{ep.env.describe(n.design)}\\n{n.reading}"\n',
  'def _reading(ep, n) -> str:\n'
  '    """The latest evaluated design\'s reading in full; for any other design what the family prints of an older reading\n'
  '    (env.older_reading: T1pub t1opc, the reading without its operating-point table)."""\n'
  '    older = getattr(ep.env, "older_reading", None)\n'
  '    if older is None:\n'
  '        return n.reading\n'
  '    last = [r["outcome"]["node"] for r in ep.records if r.get("reply") is not None\n'
  '            and r["outcome"]["kind"] in ("solve", "divergence", "archive")]\n'
  '    latest = last[-1] if last else max(x.id for x in ep.nodes if x.source == "supplied")\n'
  '    return n.reading if n.id == latest else older(n.reading)\n\n\n'
  'def _node_block(ep, n, label: str) -> str:\n    return f"{label}\\n{ep.env.describe(n.design)}\\n{_reading(ep, n)}"\n'),
 ('            return head + "\\n" + n.reading\n', '            return head + "\\n" + _reading(ep, n)\n'),
])
os.replace(D + ".tmp", D)
# ---- problem file: the stored reading of design 0 with m evaluated
sys.dont_write_bytecode = True
os.makedirs(P, exist_ok=True); n = 0
with open(P + "/T1pub_t1opc.jsonl.n", "w", newline="\n") as w:
    for l in open(R9 + "/t1op_prep/heldout/T1pub_t1op.jsonl"):
        p = json.loads(l); par = p["design0"]["params"]; r = p["reading0"]
        def num(row):
            m = re.match(r"^(\s*xm\d+\s+\S+\s+)m=(\S+)\s+(id=.*)$", row)
            if not m: return row
            v = 1.0
            for f in m.group(2).split("*"): v *= float(par[f]) if f in par else float(f)
            assert v == int(v); return "%sm=%-4d %s" % (m.group(1), v, m.group(3))
        old = r["text"]; r["text"] = "\n".join(num(x) for x in old.split("\n"))
        nat = r["result"]["diagnostics"]["native"]; nat["op"] = [num(x) for x in nat["op"]]
        assert "MOSFET" not in r["text"].split("DC:")[0].replace("MOSFET_", "", 0) or any(re.search(r"xm\d+\s+MOSFET_\d+_\d+_", x) for x in r["text"].split("\n"))
        assert not re.search(r"m=\S*MOSFET", r["text"]); assert all(("  " + x) in r["text"] for x in nat["op"])
        p["interface"] = "t1opc (12-29): as t1op, with the evaluated multiplier in the operating-point table; the table stands in the latest reading only"
        w.write(json.dumps(p, separators=(", ", ": "), ensure_ascii=False) + "\n"); n += 1
os.replace(P + "/T1pub_t1opc.jsonl.n", P + "/T1pub_t1opc.jsonl"); print("problems", n)
