#!/usr/bin/env python3
"""Prints "<finished> <failed> <partial>" for an episode dir (<run>/episodes/<method>), with the harness's own rule
(dopt/cli.py _finished at 55159df): finished = the last line is a footer without "failed"; failed episodes are rerun
and resume from their .partial; .partial files are per-decision checkpoints of episodes not yet finished.
  count_finished.py DIR [--list]   (--list: one "<state> <file>" line per episode)"""
import glob, json, os, sys


def state(path):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 65536))
            last = f.read().decode(errors="replace").strip().splitlines()[-1]
        foot = json.loads(last)
        if foot.get("type") == "footer":
            return "failed" if foot.get("failed") else "finished"
    except Exception:
        pass
    return "unreadable"


d = sys.argv[1]
eps = sorted(glob.glob(os.path.join(d, "*.jsonl")))
st = {p: state(p) for p in eps}
partial = sorted(glob.glob(os.path.join(d, "*.jsonl.partial")))
if "--list" in sys.argv:
    for p in eps:
        print(st[p], os.path.basename(p))
    for p in partial:
        print("partial", os.path.basename(p))
print(sum(v == "finished" for v in st.values()), sum(v != "finished" for v in st.values()), len(partial))
