"""patch_t1w.py DIR OLD NEW: the copy in DIR of the T1pub solver stack OLD, to live at NEW. Each old text must occur exactly n times."""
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
    ("import json, math, os, resource, sys, time\n", "import json, math, os, resource, sys, threading, time\n", 1),
    ("_LAST = {}\n", "_LAST = threading.local()   # t1w (12-29): the waveform of the solve this thread runs; a client runs its episodes as threads\n", 1),
    ('        _LAST["tran"] = a\n', "        _LAST.tran = a\n", 1),
    ("    _LAST.clear()\n", "    _LAST.tran = None\n", 1),
    ('_ripple(_LAST.get("tran"))', "_ripple(_LAST.tran)", 1),
])
patch("agfeas/agfeas_eval.py", [(OLD, NEW, 3)])
patch("ngspice_trace/ngspice.sh", [(OLD, NEW, 1)])
print("patched", D)
