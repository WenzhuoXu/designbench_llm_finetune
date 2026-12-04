"""Per-episode EngiBench objective vs start / ordinary / better witnesses (unclipped fraction f)."""
import glob, json, math, sys
d = sys.argv[1]
rows = []
for p in sorted(glob.glob(d + "/engibench_*__s0.jsonl")):
    recs = [json.loads(l) for l in open(p) if l.strip()]
    h, foot = recs[0], recs[-1]
    pr = h["problem"]
    w = pr["witnesses_private"]
    o, b = float(w["ordinary"]["objective"]), float(w["better"]["objective"])
    r0 = pr["reading0"]["result"]
    r0 = json.loads(r0) if isinstance(r0, str) else r0
    s0 = r0.get("objective")
    sc = foot["score"]
    x = sc.get("objective_B")
    f = (o - x) / (o - b) if x is not None and o != b else None
    x20 = None
    ds = [r for r in recs if r.get("type") == "decision"]
    kinds = {}
    for r in ds:
        k = r["outcome"]["kind"]; kinds[k] = kinds.get(k, 0) + 1
    rows.append({"id": h["problem_id"], "fam": h["family"].replace("engibench_", ""), "start": s0, "ordinary": o,
                 "better": b, "obj_B": x, "f_B": f, "S_20": sc["S_20"], "S_B": sc["S_B"], "q_B": sc["q_B"],
                 "first_feas": sc.get("first_feasible_call"), "kinds": kinds, "dir": pr["objective"]["direction"]})
for r in rows:
    print(json.dumps(r))
for fam in sorted({r["fam"] for r in rows}):
    rs = [r for r in rows if r["fam"] == fam]
    fs = [r["f_B"] for r in rs if r["f_B"] is not None]
    print(fam, "n", len(rs), "mean f_B", sum(fs) / len(fs), "median f_B", sorted(fs)[len(fs) // 2],
          "beat better", sum(f >= 1 for f in fs), "no gain over ordinary", sum(f <= 0 for f in fs),
          "obj_B/ordinary median", sorted(r["obj_B"] / r["ordinary"] for r in rs)[len(rs) // 2],
          "better/ordinary median", sorted(r["better"] / r["ordinary"] for r in rs)[len(rs) // 2])
