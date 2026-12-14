"""Where a held-out measurement stands: charged calls per episode against its budget (reads only).
usage: eval_prog.py RUNS_DIR"""
import glob, json, os, sys, time
now = time.time()
for fam in ("T1pub", "T4", "T3"):
    rows = []
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "episodes_" + fam, "*", "*.jsonl*"))):
        h = None; ch = 0; nd = 0; lastw = 0.0; foot = False
        for l in open(f):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if h is None:
                h = r; continue
            if r.get("type") == "decision":
                nd += 1; ch += int((r.get("outcome") or {}).get("charged") or 0); lastw = float(r.get("wall_s") or 0)
            if r.get("type") == "footer":
                foot = True; lastw = float(r.get("wall_s") or lastw)
        B = h.get("budget") or h.get("B") or (h.get("problem") or {}).get("budget")
        rows.append((os.path.basename(f), foot and not f.endswith(".partial"), nd, ch, B, lastw, now - os.path.getmtime(f)))
    done = [r for r in rows if r[1]]; part = [r for r in rows if not r[1]]
    w = sorted(r[5] for r in done)
    print("%s: finished %d (calls %s; wall s min %.0f med %.0f max %.0f), open %d" % (
        fam, len(done), sorted(set(r[3] for r in done)), w[0] if w else 0, w[len(w) // 2] if w else 0, w[-1] if w else 0, len(part)))
    for r in part:
        print("   %-40s decisions %3d charged %3d budget %s last decision at +%.0f s, file age %.0f s" % (r[0], r[2], r[3], r[4], r[5], r[6]))
print("header keys of the last file:", sorted(h.keys()))
