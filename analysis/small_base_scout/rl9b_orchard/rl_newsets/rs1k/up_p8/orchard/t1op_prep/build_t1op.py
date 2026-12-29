#!/usr/bin/env python3
"""T1pub interface copies t1op (coordinator 12-28 21:15). New files only:
  R9/harness_t1op/dopt        <- harness_rs1/dopt        (families/t1pub_analog/env.py changed)
  R9/lab27/t1op/stack         <- lab27/t1c/stack         (agfeas_eval.py, sor.py, ngspice.sh changed)
The copies are made by build_t1op.sh; this script patches the four files in them (each old text must occur exactly
once; written by temp name + rename). argv: R9"""
import os, sys

R9 = sys.argv[1]
OLD, NEW = R9 + "/lab27/t1c/stack", R9 + "/lab27/t1op/stack"


def patch(path, subs):
    b = open(path, "rb").read()
    assert b"\r" not in b, path
    t = b.decode()
    for old, new, n in subs:
        assert t.count(old) == n, (path, t.count(old), old[:80])
        t = t.replace(old, new)
    tmp = path + ".t1op_tmp"
    with open(tmp, "w", newline="\n") as f:
        f.write(t)
    os.chmod(tmp, os.stat(path).st_mode)
    os.replace(tmp, path)
    print("patched", path)


EV = [
    (OLD, NEW, 3),
    ('m = re.match(r"MOSFET_\\d+_\\d+_([LWM])_(\\w+?)_([NP])MOS$", p)',
     'm = re.match(r"MOSFET_(\\d+_\\d+)_([LWM])_(\\w+?)_([NP])MOS$", p)', 1),
    ('kinds[p], owner[p] = m.group(1), "%s_%s" % (m.group(2), m.group(3))',
     '# t1op: the group number is part of the key, so the area sums every group (perf_extraction_amp.py 199-220)\n'
     '            kinds[p], owner[p] = m.group(2), "MOSFET_%s_%s_%s" % (m.group(1), m.group(3), m.group(4))', 1),
    ('                if re.search(r"error|fatal|timeout|could not|singular|too small|aborted", l, re.I) \\\n'
     '                        and len(out["errors"]) < 12:',
     '                if "<<NAN" in l:      # t1op: a printed value that is not a number, not an error message\n'
     '                    continue\n'
     '                if re.search(r"error|fatal|timeout|could not|singular|too small|aborted", l, re.I) \\\n'
     '                        and len(out["errors"]) < 12:', 1),
]
SOR = [(OLD, NEW, 1)]
SH = [(OLD, NEW, 1)]

ENV = [
    ('AGFEAS = os.environ.get("DOPT_AGFEAS", "/trace/scratch/biosimmlab/wxu2/dopt/agfeas_20261211")',
     'AGFEAS = os.environ.get("DOPT_AGFEAS", "%s/agfeas")' % NEW, 1),
    ('all 11 limits hold and the objective exists (SR, GBW and P > 0).\n',
     'all 11 limits hold and the objective exists (SR, GBW and P > 0).\n'
     't1op (12-28): a reading carries the simulator\'s operating point of every transistor; MOSFET groups that share a\n'
     'role name are separate devices (MOSFET_<a>_<b>_<role>), all counted in the area.\n', 1),
    ('def group_of(amp: str) -> str:\n',
     'def op_table(A: dict, dev_of: Dict[str, str], text: str) -> List[str]:\n'
     '    """One row per transistor of the unity-gain buffer xop5: the values the op deck prints (id, gm, gds in uA and uS),\n'
     '    with the device name of the verbs and the multiplier expression of the netlist. A value ngspice did not print as a\n'
     '    number is \'n/a\'."""\n'
     '    inst = {}\n'
     '    for x, rest in re.findall(r"^(xm\\w+)\\s+\\S+\\s+\\S+\\s+\\S+\\s+\\S+\\s+sky130_fd_pr__\\w+(.*)$", A["netlist"], re.I | re.M):\n'
     '        g, m = re.search(r"\\bl=\'(\\w+)\'", rest), re.search(r"\\bm=\'([^\']+)\'", rest)\n'
     '        inst[x.lower()] = (dev_of.get(g.group(1), "?") if g else "?", m.group(1) if m else "?")\n'
     '    vals: Dict[str, Dict[str, float]] = {}\n'
     '    for x, q, v in re.findall(r"@m\\.xop5\\.(xm\\w+)\\.m\\S+\\[(\\w+)\\]\\s*=\\s*([-+0-9.eE]+)", text):\n'
     '        vals.setdefault(x, {})[q] = float(v)\n'
     '    if not vals:\n'
     '        return []\n'
     '    c = lambda d, q, f, s=1.0: (f % (d[q] * s)) if q in d else "n/a"\n'
     '    rows = []\n'
     '    for x in sorted(inst, key=lambda s: int(re.sub(r"\\D", "", s) or 0)):\n'
     '        d = vals.get(x, {})\n'
     '        rows.append("%-5s %-14s m=%-26s id=%suA gm=%suS gds=%suS vgs=%s vds=%s vth=%s vdsat=%s" % (\n'
     '            x, inst[x][0], inst[x][1], c(d, "id", "%8.3f", 1e6), c(d, "gm", "%8.2f", 1e6), c(d, "gds", "%8.3f", 1e6),\n'
     '            c(d, "vgs", "%6.3f"), c(d, "vds", "%6.3f"), c(d, "vth", "%6.3f"), c(d, "vdsat", "%6.3f")))\n'
     '    return rows\n\n\n'
     'def group_of(amp: str) -> str:\n', 1),
    ('        self.typ = {}\n'
     '        for p, k in self.kind.items():\n'
     '            if k in "WLM":\n'
     '                m = re.match(r"MOSFET_\\d+_\\d+_[LWM]_(\\w+?)_([NP])MOS$", p)\n'
     '                name = "%s_%sMOS" % (m.group(1), m.group(2))\n'
     '                self.dev.setdefault(name, {})[k] = p\n'
     '                self.typ[name] = m.group(2) + "MOS"\n',
     '        self.typ = {}\n'
     '        self.dev_of = {}                                      # W/L/M param -> device\n'
     '        grp = {p: re.match(r"MOSFET_(\\d+_\\d+)_[LWM]_(\\w+?)_([NP])MOS$", p) for p, k in self.kind.items() if k in "WLM"}\n'
     '        nums: Dict[str, set] = {}                             # role name -> its MOSFET group numbers\n'
     '        for m in grp.values():\n'
     '            nums.setdefault("%s_%sMOS" % (m.group(2), m.group(3)), set()).add(m.group(1))\n'
     '        for p, m in grp.items():\n'
     '            name = "%s_%sMOS" % (m.group(2), m.group(3))\n'
     '            if len(nums[name]) > 1:                           # several groups of one role: the number names the device\n'
     '                name = "MOSFET_%s_%s" % (m.group(1), name)\n'
     '            self.dev.setdefault(name, {})[self.kind[p]] = p\n'
     '            self.typ[name] = m.group(3) + "MOS"\n'
     '            self.dev_of[p] = name\n', 1),
    ('"code": "agfeas_20261211/obj/sor.py"}}', '"code": "agfeas_20261211/obj/sor.py, area over all MOSFET groups (t1op)"}}', 1),
    ('"op": r.get("op_xop5") or [],', '"op": op_table(self.A, self.dev_of, r.get("op_text") or ""),', 1),
    ('(unity-gain buffer copy, 25 C)', '(unity-gain buffer copy, 27 C)', 1),
]
patch(NEW + "/agfeas/agfeas_eval.py", EV)
patch(NEW + "/agfeas/obj/sor.py", SOR)
patch(NEW + "/ngspice_trace/ngspice.sh", SH)
patch(R9 + "/harness_t1op/dopt/families/t1pub_analog/env.py", ENV)
