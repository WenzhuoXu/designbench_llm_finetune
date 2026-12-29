"""patch_t1ope.py DIR OLD NEW: the copy in DIR of the T1pub solver stack OLD, to live at NEW. Each old text must occur exactly n times."""
import os
import sys

D, OLD, NEW = sys.argv[1:4]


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


patch("agfeas/obj/sor.py", [
    (OLD, NEW, 1),
    ('    out["dup_time_points"] = int(np.sum(np.diff(t) == 0))\n',
     '    out["dup_time_points"] = int(np.sum(np.diff(t) == 0))\n'
     "    # stage 18: largest |vout/v - 1| in the late window of each edge; v = the edge's settled input level, the median the settling rule takes\n"
     "    vi, e = tr[:, 1], []\n"
     "    dv = np.diff(vi)\n"
     "    if (dv > 0).any() and (dv < 0).any():\n"
     "        t0, t1 = t[np.where(dv > 0)[0][0]], t[np.where(dv < 0)[0][0]]\n"
     "        for v, lo, hi in ((np.median(vi[(t > t0) & (t < t1)]), 151e-6, 201e-6), (np.median(vi[t < t0]), 351e-6, 401e-6)):\n"
     "            m = (t >= lo) & (t <= hi)\n"
     "            if m.any():\n"
     "                e.append(float(np.max(np.abs((vo[m] - v) / v))))\n"
     "    if len(e) == 2 and np.isfinite(e).all():\n"
     '        out["late_err"] = max(e)\n', 1),
])
patch("agfeas/agfeas_eval.py", [(OLD, NEW, 3)])
patch("ngspice_trace/ngspice.sh", [(OLD, NEW, 1)])
print("patched", D)
