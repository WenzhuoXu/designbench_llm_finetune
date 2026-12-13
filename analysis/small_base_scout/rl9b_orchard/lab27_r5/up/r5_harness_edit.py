"""lab27 round 5 (coordinator 12-13 02:0x): the edits that make lab27/r5/harness_r5, a cp -a of dopt_b1_9b/harness
(55159df; the harness running stages read, which is only read here), solve T4 on the v4.2 solver of record and carry T2pub.
  families/__init__.py  <- families_init_r5.py: T4_thermal (and so the spec id "T4", which the records carry and
                           family_of() returns) maps to t4_thermal_r2.ThermalEnvR2; T2pub_airfoil registered, alias
                           "T2pub" (family_of("T2pub") = "T2pub"). Nothing else in the registry changes.
  cli.py _save          a problem without a `better` witness (v4.2 T4 and T2pub until the label runs end) raises KeyError
                        in dopt.score; the log is then stored unscored (the drc t2pub / t4r2 copies do the same);
  cli.py llm one()      the result line takes S_B None for such a log instead of raising after the save.
  solver_check.py       TIMING gains cpu_s (XFOIL CPU time in T2pub diagnostics.native; the drc t2pub copy's line).
The two packages (t4_thermal_r2 from /project/community/wxu2/t4rev2/v42, t2pub_airfoil of commit 00ebe37) are copied
by install_r5.sh before this runs. usage: $DOPT_PY -I r5_harness_edit.py HARNESS_R5 FAMILIES_INIT_R5"""
import hashlib
import os
import sys

H, INIT = sys.argv[1], sys.argv[2]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def edit(path, md5_before, subs):
    m = md5(path)
    assert m.startswith(md5_before), f"{path}: md5 {m}, expected {md5_before}"
    s = open(path, encoding="utf-8").read()
    for old, new in subs:
        n = s.count(old)
        assert n == 1, f"{path}: {n} matches of {old!r}"
        s = s.replace(old, new)
    with open(path + ".r5tmp", "w", encoding="utf-8", newline="\n") as f:
        f.write(s)
    os.replace(path + ".r5tmp", path)
    print(f"{os.path.relpath(path, H)}: {m[:8]} -> {md5(path)[:8]}")


edit(os.path.join(H, "dopt/cli.py"), "ccab0f602537b29b172f9478666a0807", [
    ("    sc = None if ep.failed else episode_score(ep.log_records())\n    ep.write(path + \".tmp\", score=sc)\n",
     "    try:\n        sc = None if ep.failed else episode_score(ep.log_records())\n"
     "    except KeyError:    # lab27 r5 copy: the problem has no better witness yet (v4.2 T4, T2pub); the log is stored unscored\n"
     "        sc = None\n    ep.write(path + \".tmp\", score=sc)\n"),
    ("        return path, (ep.failed or sc[\"S_B\"])\n",
     "        return path, (ep.failed or (None if sc is None else sc[\"S_B\"]))   # lab27 r5 copy: an unscored log\n"),
])
edit(os.path.join(H, "dopt/solver_check.py"), "843db9d83b", [
    ('TIMING = ("solver_seconds", "solve_seconds", "wall_s", "seconds")\n',
     'TIMING = ("solver_seconds", "solve_seconds", "wall_s", "seconds", "cpu_s")   # lab27 r5 copy: XFOIL CPU time (T2pub diagnostics.native.cpu_s) is timing\n'),
])
init = os.path.join(H, "dopt/families/__init__.py")
m = md5(init)
assert m == "e723732d6f547ad50527dfa06ec2c355", f"{init}: md5 {m}"
with open(INIT, "rb") as f:
    b = f.read()
with open(init + ".r5tmp", "wb") as f:
    f.write(b)
os.replace(init + ".r5tmp", init)
print(f"dopt/families/__init__.py: {m[:8]} -> {md5(init)[:8]}")
