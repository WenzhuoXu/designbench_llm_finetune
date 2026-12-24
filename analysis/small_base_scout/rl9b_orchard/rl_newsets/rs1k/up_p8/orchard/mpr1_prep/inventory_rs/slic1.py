"""slic1.py: task counts of the released SLIC training file and three of its stored start states through the installed evaluator."""
import collections, json, os, subprocess, sys, time
import pandas as pd
R = os.environ["SLIC_REPO"]
d = pd.read_parquet(R + "/data/standard/train.parquet")
x = d["extra_info"]
ek = x.apply(lambda e: e["env_kwargs"])
topo = ek.apply(lambda k: k["topology"])
print("rows", len(d), "topologies", topo.nunique(), "splits", dict(collections.Counter(x.apply(lambda e: e.get("split")))),
      "starts", dict(collections.Counter(x.apply(lambda e: e.get("initial_state_class")))), "goal levels", dict(collections.Counter(x.apply(lambda e: str(e.get("goal_level"))))))
k = ek.iloc[0]
print("env_kwargs", list(k), "task_data", list(k["task_data"]))
p = subprocess.Popen([sys.executable, "-u", sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
for i in (0, 3000, 6000):
    t = ek.iloc[i]["task_data"]
    def g(*ks):
        for q in ks:
            if q in t and t[q] is not None: return t[q]
    s0 = t["initial_state"]; net = t["structure"]["netlist"]; par = next((s0[q] for q in s0 if "param" in q.lower()), None)
    if net is None or par is None:
        print("fields", {a: str(b)[:120] for a, b in t.items()}); break
    par = json.loads(par) if isinstance(par, str) else {a: b for a, b in dict(par).items() if b is not None}
    t0 = time.time()
    p.stdin.write(json.dumps({"id": i, "topology": ek.iloc[i]["topology"], "netlist": net, "params": par, "tech_node": "65nm"}) + "\n"); p.stdin.flush()
    o = json.loads(p.stdout.readline())
    m = o.get("metrics") or {}
    print(i, ek.iloc[i]["topology"], "ok", o.get("ok"), "seconds", o.get("seconds"), "wall %.2f" % (time.time() - t0), {a: m.get(a) for a in ("gain_dB", "power_uW", "bandwidth_MHz", "phase_margin_deg", "valid")}, str(o.get("error"))[:200],
          "stored", {a: (s0["metrics"] or {}).get(a) for a in ("gain_dB", "power_uW", "bandwidth_MHz", "phase_margin_deg")}, "fields", list(s0))
p.stdin.close()
