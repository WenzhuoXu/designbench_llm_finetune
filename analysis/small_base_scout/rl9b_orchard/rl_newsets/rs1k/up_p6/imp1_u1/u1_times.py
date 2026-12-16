"""imp1 update 1: per-session wall, step (op_step) time beyond the solve = reward time, by cell; local searches run in
the run cache (time, wall, d0 or not); seed-cache hits. python3 u1_times.py RUN STEP_DIR POOL"""
import glob, json, os, statistics as st, sys
from collections import defaultdict
run, sd, pool = sys.argv[1], sys.argv[2], sys.argv[3]
cells = defaultdict(list)
longest = []
for f in sorted(glob.glob(os.path.join(sd, "*.jsonl"))):
    R = [json.loads(l) for l in open(f)]
    h, ft = R[0], R[-1]
    fam = h["family"]
    at = int((h.get("branch") or {}).get("at_decision") or 0)
    def feas(r):
        res = ((r.get("node") or {}).get("result") or {})
        return bool(res.get("feasible")) and res.get("objective") is not None
    ph = "improve" if any(feas(r) for r in R if r.get("type") == "supplied" or (r.get("type") == "decision" and r["t"] < at)) else "repair"
    dec = [r for r in R if r.get("type") == "decision" and r["t"] >= at]
    live = [r for r in dec if (r.get("wall_s") or 0) > 0.05 or (r["outcome"].get("solve_wall_s") or 0) > 0.05]
    solve = sum(float(r["outcome"].get("solve_wall_s") or 0) for r in live)
    step = sum(float(r.get("wall_s") or 0) for r in live)
    end = os.path.getmtime(f)
    w = float(ft.get("wall_s") or 0) if ft.get("type") == "footer" else None
    key = f"{fam}|{ph}"
    cells[key].append((w, step, solve, len(live), max([float(r.get('wall_s') or 0) for r in live] or [0])))
    longest.append((w or 0, os.path.basename(f), key, h["problem"]["problem_id"], len(live), round(step), round(solve), end))
print("cell: sessions | session wall median/max s | live steps | step wall sum median/max | solve sum median | step-solve (reward) median/max")
for k, v in sorted(cells.items()):
    ws = [x[0] for x in v if x[0] is not None]
    rw = [x[1] - x[2] for x in v]
    print(k, len(v), "|", round(st.median(ws)) if ws else None, round(max(ws)) if ws else None, "|", sum(x[3] for x in v), "|",
          round(st.median([x[1] for x in v])), round(max(x[1] for x in v)), "|", round(st.median([x[2] for x in v])), "|",
          round(st.median(rw)), round(max(rw)))
longest.sort(reverse=True)
print("longest sessions (wall, file, cell, problem, live steps, step wall, solve):")
for x in longest[:10]:
    print(" ", round(x[0]), x[1][:20], x[2], x[3], x[4], x[5], x[6])
print("first / last session end:", min(x[7] for x in longest), max(x[7] for x in longest))
# searches run in this update (run cache) and seed hits possible
c = [json.load(open(p)) for p in glob.glob(os.path.join(run, "lsearch_cache", "*", "*.json"))]
d0 = [o for o in c if o["crn_key"].split("|")[1] == o["design_key"]]
print("searches run:", len(c), "of them L(d0):", len(d0), "| wall median/max s:", round(st.median([o["wall_s"] for o in c])),
      round(max(o["wall_s"] for o in c)), "| calls median:", st.median([o["calls"] for o in c]),
      "| s per call median:", round(st.median([o["wall_s"] / max(1, o["calls"]) for o in c]), 1),
      "| total search wall h:", round(sum(o["wall_s"] for o in c) / 3600, 1))
ts = sorted(o["time"] for o in c)
print("search finish times first/last:", ts[0], ts[-1])
seed = glob.glob(os.path.join(pool, "lsearch_seed", "*", "*.json"))
print("seed searches available:", len(seed))
