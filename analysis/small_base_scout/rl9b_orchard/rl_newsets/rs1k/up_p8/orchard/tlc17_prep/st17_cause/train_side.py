"""Stage 17 cause readout, items 1, 2, 4 and the logged part of 3. Reads R/tlc17_records.jsonl and R/logs/train_tlc.log only."""
import csv, json, re, collections, statistics as st
R = "/project/community/wxu2/dopt_b1_9b/tlc17b/"
O = "/project/community/wxu2/dopt_b1_9b/st17_cause/"
NEW = {"solve", "divergence", "archive"}
Q = 0.5
def w(c): return 0.3 + 0.7 * (41 - c) / 40.0
def pct(v, q):
    v = sorted(v)
    if not v: return float("nan")
    k = (len(v) - 1) * q; i = int(k); j = min(i + 1, len(v) - 1)
    return v[i] + (v[j] - v[i]) * (k - i)
recs, seen = {}, collections.Counter()
for line in open(R + "tlc17_records.jsonl"):
    r = json.loads(line); seen[r["step"]] += 1; recs[r["step"]] = r
print("records", sum(seen.values()), "steps", min(recs), max(recs), "doubled", [s for s, n in seen.items() if n > 1])
STEPS = [s for s in sorted(recs) if s <= 112]
BIN = lambda s: (s - 1) // 28
BN = ["1-28", "29-56", "57-84", "85-112"]
short = lambda p: "T1s" if p.startswith("T1s") else p.replace("T1pub_", "")
rows_u, groups, reps = [], [], []
chk = 0
state_feas = collections.Counter(); prev = {}
for s in STEPS:
    r = recs[s]
    by = collections.defaultdict(list)
    for x in r["rows"]: by[x["uid"]].append(x)
    n = collections.Counter()
    for uid, xs in by.items():
        c = int(xs[0]["c0"]) + 1; fam = short(xs[0]["problem_id"]); lps = []
        for x in xs:
            if x.get("Lp") is None: n["lost"] += 1; continue
            floor = x["kind"] not in NEW or x["think_end"] == "budget"
            k = "floor" if floor else "feas" if x["feas"] else "infeas"
            if floor:
                assert abs(x["Lp"] + Q) < 1e-9
                n["floor_budget_valued" if (x["think_end"] == "budget" and x["kind"] in NEW) else "floor_nodesign"] += 1
                n["kind_" + str(x["kind"])] += 1
                if x["valued"] and x["feas"]: n["floor_but_feasible"] += 1
            elif not x["feas"]: assert abs(x["Lp"] - Q * (x["p"] - 1)) < 1e-6
            n[k] += 1; lps.append(x["Lp"])
            reps.append((s, fam, c, k, x["p"] if x["valued"] else None, bool(x["valued"] and x["feas"]), x["kind"], x["think_end"]))
        same = max(lps) - min(lps) <= 1e-9
        g = {"s": s, "fam": fam, "c": c, "dL": max(lps) - min(lps), "dx": w(c) * (max(lps) - min(lps)), "same": same, "n": len(lps),
             "allfeas": all((not (x["kind"] not in NEW or x["think_end"] == "budget")) and x["feas"] for x in xs),
             "nfeas": sum(1 for x in xs if x["valued"] and x["feas"]),
             "dLne": None}
        ne = [x["Lp"] for x in xs if not (x["kind"] not in NEW or x["think_end"] == "budget")]
        if len(ne) >= 2: g["dLne"] = max(ne) - min(ne)
        groups.append(g); n["same"] += same; n["groups"] += 1
        # state held by the slot: the reply applied at the update before, same episode
        key = (xs[0]["slot"], xs[0]["ep"])
        if c == 1: state_feas["design0"] += 1
        elif key in prev: state_feas["feasible" if prev[key] else "infeasible"] += 1
        else: state_feas["unknown"] += 1
    grp_on = sum(1 for g in r["groups"] if g["on"])
    chk += (n["groups"] - n["same"] != grp_on)
    keep = dict(prev)
    for x in r["rows"]:
        if r["chosen"].get(str(x["slot"])) == x["sess"]: keep[(x["slot"], x["ep"])] = bool(x["feas"])
    prev = keep
    gs = [g for g in groups if g["s"] == s]
    t1 = [g for g in gs if g["fam"] != "T1s"]
    rows_u.append({"step": s, "slots": n["groups"], "slots_identical_L": n["same"], "infeasible": n["infeas"], "feasible": n["feas"], "floor": n["floor"],
        "floor_no_design": n["floor_nodesign"], "floor_budget_with_design": n["floor_budget_valued"],
        "dL_med": pct([g["dL"] for g in gs], .5), "dL_p90": pct([g["dL"] for g in gs], .9), "dx_med": pct([g["dx"] for g in gs], .5), "dx_p90": pct([g["dx"] for g in gs], .9),
        "c_med_T1pub": pct([g["c"] for g in t1], .5), "c_p10_T1pub": pct([g["c"] for g in t1], .1), "c_p90_T1pub": pct([g["c"] for g in t1], .9), "c_max_T1pub": max(g["c"] for g in t1),
        **{"n_" + k: sum(1 for g in gs if g["fam"] == k) for k in sorted({short(x["problem_id"]) for x in recs[1]["rows"]})}})
print("updates whose identical-L count differs from the trainer's groups_on:", chk)
print("state of the slot at the sampled call:", dict(state_feas))
# trainer log
log = {}
for line in open(R + "logs/train_tlc.log", errors="replace"):
    m = re.search(r"step:(\d+) - (gpk/.*)", line)
    if m:
        d = {}
        for kv in m.group(2).split(" - "):
            if ":" in kv:
                k, v = kv.split(":", 1)
                try: d[k] = float(re.sub(r"np\.\w+\((.*)\)", r"\1", v.strip()))
                except ValueError: pass
        log[int(m.group(1))] = d
print("logged steps", len(log), min(log), max(log))
print("actor / kl keys:", sorted(k for k in log[60] if k.startswith("actor") or "kl" in k.lower() or "norm" in k))
MK = ["actor/pg_loss", "actor/kl_loss", "actor/loss", "actor/grad_norm", "actor/ppo_kl", "actor/logratio_abs", "mpr/sampler_carried_min"]
for u in rows_u:
    d = log.get(u["step"], {})
    r = recs[u["step"]]
    for k in MK: u[k] = d.get(k)
    u["Z_pg"] = r["Z_pg"]; u["N"] = r["N"]
    for f, z in r["Z_anc"].items(): u["Z_" + f] = z
with open(O + "ST17_PER_UPDATE.csv", "w", newline="") as f:
    W = csv.DictWriter(f, fieldnames=list(rows_u[0]), lineterminator="\n"); W.writeheader()
    for u in rows_u: W.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in u.items()})
def m(v): v = [x for x in v if x is not None]; return sum(v) / len(v) if v else float("nan")
print("\nITEM 1 per bin (mean per update; min-max for identical)")
for b in range(4):
    U = [u for u in rows_u if BIN(u["step"]) == b]
    I = [u["slots_identical_L"] for u in U]
    print(BN[b], "identical %.2f (%d-%d)" % (m(I), min(I), max(I)), " ".join("%s %.1f" % (k, m([u[k] for u in U])) for k in ("infeasible", "feasible", "floor", "floor_no_design", "floor_budget_with_design")),
          "dL med/p90 (pooled slots) %.4f %.4f dx %.4f %.4f" % tuple(pct([g[k] for g in groups if BIN(g["s"]) == b], q) for k in ("dL", "dx") for q in (.5, .9)))
tot = collections.Counter()
for g in groups:
    if g["same"]: tot["same"] += 1; tot["same_allfeas"] += g["allfeas"]
tot["slots"] = len(groups)
print("total", dict(tot), "splits", {k: sum(u[k] for u in rows_u) for k in ("infeasible", "feasible", "floor", "floor_no_design", "floor_budget_with_design")})
print("floor kinds", collections.Counter((r[6], r[7]) for r in reps if r[3] == "floor"))
fams = sorted({g["fam"] for g in groups if g["fam"] != "T1s"}) + ["T1s"]
print("\nITEM 1 by circuit: slots, identical (of these all 8 feasible at one level), dL med p90, dx med p90, dL med p90 without floor replies, infeas/feas/floor share, groups with >=1 crossing")
for f in fams + ["T1pub all"]:
    G = [g for g in groups if g["fam"] == f or (f == "T1pub all" and g["fam"] != "T1s")]
    P = [r for r in reps if r[1] == f or (f == "T1pub all" and r[1] != "T1s")]
    ne = [g["dLne"] for g in G if g["dLne"] is not None]
    print("%-14s %5d %4d %4d | %.4f %.4f | %.4f %.4f | %.4f %.4f | %.3f %.3f %.3f | %.3f" % (f, len(G), sum(g["same"] for g in G), sum(g["same"] and g["allfeas"] for g in G),
        pct([g["dL"] for g in G], .5), pct([g["dL"] for g in G], .9), pct([g["dx"] for g in G], .5), pct([g["dx"] for g in G], .9), pct(ne, .5), pct(ne, .9),
        *[sum(1 for r in P if r[3] == k) / len(P) for k in ("infeas", "feas", "floor")], sum(1 for g in G if g["nfeas"]) / len(G)))
print("\nITEM 2 call index of T1pub slots by bin: p10 med p90 max, share c<=5, 6-10, 11-20, 21-40; T1s med")
for b in range(4):
    c = [g["c"] for g in groups if BIN(g["s"]) == b and g["fam"] != "T1s"]; t = [g["c"] for g in groups if BIN(g["s"]) == b and g["fam"] == "T1s"]
    print(BN[b], pct(c, .1), pct(c, .5), pct(c, .9), max(c), " ".join("%.3f" % (sum(1 for x in c if a <= x <= z) / len(c)) for a, z in ((1, 5), (6, 10), (11, 20), (21, 40))), "| T1s", pct(t, .1), pct(t, .5), pct(t, .9))
print("slots per update by circuit: min-max, total, median c")
for f in fams:
    v = [sum(1 for g in groups if g["s"] == s and g["fam"] == f) for s in STEPS]
    print("%-14s %d-%d total %d med c %.0f" % (f, min(v), max(v), sum(v), pct([g["c"] for g in groups if g["fam"] == f], .5)))
print("\nITEM 3 logged, by bin: mean (min, max)")
for k in MK:
    print("%-26s" % k, " | ".join("%.3e (%.3e, %.3e)" % (m([u[k] for u in rows_u if BIN(u["step"]) == b]), min(u[k] for u in rows_u if BIN(u["step"]) == b and u[k] is not None), max(u[k] for u in rows_u if BIN(u["step"]) == b and u[k] is not None)) for b in range(4)))
print("steps without a log line", [u["step"] for u in rows_u if u["actor/pg_loss"] is None])
print("\nITEM 4 by circuit and bin: mean p over designs / feasible share of all replies / mean c / replies")
for f in fams + ["T1pub all"]:
    out = []
    for b in range(4):
        P = [r for r in reps if BIN(r[0]) == b and (r[1] == f or (f == "T1pub all" and r[1] != "T1s"))]
        out.append("%.3f / %.3f / %4.1f / %d" % (m([r[4] for r in P]), sum(r[5] for r in P) / len(P), m([r[2] for r in P]), len(P)))
    print("%-14s" % f, " | ".join(out))
print("\nended chains by circuit and bin: feasible/ended, median calls of the feasible ones")
E = [e for s in STEPS for e in recs[s]["progress"]["ended"]]
for f in fams:
    out = []
    for b in range(4):
        e = [x for x in E if BIN(x["ended"]) == b and short(x["problem_id"]) == f]
        k = [x["calls"] for x in e if x["feas"]]
        out.append("%d/%d med %s" % (len(k), len(e), pct(k, .5) if k else "-"))
    print("%-14s" % f, " | ".join(out))
