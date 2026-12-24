"""series.py: mpr1 per update: KL and policy terms of the loss, phase times; cumulative visits, admitted and retired at once by chain
length, by counted calls and by cell (rules of vis.py). Stored records only."""
import collections, json, re
R9 = "/project/community/wxu2/dopt_b1_9b"
Ct = collections.Counter
span = json.load(open(R9 + "/mpr1_build/inv_rs/spans.json"))
G2 = {}
for l in open(R9 + "/pool_mpr1/pool.jsonl"):
    e = json.loads(l)
    for g in e["chain"]:
        G2[g["gid"]] = (e, g)
K = ("actor/pg_loss", "actor/kl_loss", "actor/ppo_kl", "actor/grad_norm", "gpk/early_ref_s", "timing_s/update_actor", "timing_s/gen", "timing_s/step")
S = {}
for l in open(R9 + "/mpr1/logs/train_mpr.log", errors="replace"):
    m = re.search(r"step:(\d+) - ", l)
    if m:
        for k in K:
            q = re.search(re.escape(k) + r":(-?[0-9.e+-]+)", l)
            if q:
                S.setdefault(int(m.group(1)), {})[k] = float(q.group(1))
print("| update | " + " | ".join(K) + " | abs(kl_loss / pg_loss) |\n|---|" + "---|" * (len(K) + 1))
for s, v in sorted(S.items()):
    r = abs(v["actor/kl_loss"] / v["actor/pg_loss"]) if v.get("actor/pg_loss") else float("nan")
    print(f"| {s} | " + " | ".join("%.4g" % v[k] if k in v else "-" for k in K) + f" | {r:.4f} |")
M = [json.loads(l) for l in open(R9 + "/mpr1/mpr_records.jsonl")]
T = collections.defaultdict(Ct)
for m in M:
    on = collections.defaultdict(list)
    for t in m["trajectories"]:
        if t.get("half") == "bridge" and t.get("guided") is None:
            on[t["prefix_id"]].append(t)
    for o in m["guided"]:
        gid = o["chain"]["gid"] if isinstance(o["chain"], dict) else o["chain"]
        e, g = G2[gid]
        nm = sum(1 for t in on[o["prefix_id"]] if t.get("valued", True) and not t.get("mfail") and abs(t["D"]) <= 1e-12 and t["G"] >= g["G"] - 1e-12)
        for k in (("turns", g["L"]), ("calls", span[gid]), ("cell", o["cell"]), ("writer", g["writer"]), ("update", m["step"]), ("all", "")):
            T[k].update(v=1, a=int(bool(o["admit"])), r=int(nm >= 2), z=int(nm == 0))
print("\nupdates", [m["step"] for m in M])
print("| by | value | visits | admitted | retired at once | no sibling matches |\n|---|---|---|---|---|---|")
for k, v in sorted(T.items(), key=lambda x: (x[0][0], str(x[0][1]))):
    print(f"| {k[0]} | {k[1]} | {v['v']} | {v['a']} | {v['r']} | {v['z']} |")
