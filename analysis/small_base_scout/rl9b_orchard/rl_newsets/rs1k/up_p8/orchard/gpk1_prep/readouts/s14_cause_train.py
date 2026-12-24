"""s14_cause_train.py OUT: STAGE14_CAUSE items 3 and 4 from gpk1g's stored records and session logs (stdlib)."""
import collections, glob, importlib.util, json, math, os, re, sys
R9 = "/project/community/wxu2/dopt_b1_9b"
RUN, OUT = R9 + "/gpk1g", sys.argv[1]
os.makedirs(OUT, exist_ok=True)
sp = importlib.util.spec_from_file_location("kit", R9 + "/t4d1_prep/kit/t4d1_score.py")
K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
C, dd = collections.Counter, collections.defaultdict
REC = {}
for l in open(RUN + "/gpk_records.jsonl"):
    r = json.loads(l); REC[r["step"]] = r
POOL = {}
for l in open(R9 + "/pool_gpk1i/pool.jsonl"):
    e = json.loads(l); POOL[e["prefix_id"]] = e
F27 = {}
for l in open(R9 + "/pool_gpk1i/fixed_27b.jsonl"):
    e = json.loads(l); F27[e["prefix_id"]] = e
T = {}
for f in sorted(glob.glob(R9 + "/gpk1_build/chain1/gen/chain_[0-9]*.json")):
    T.update(json.load(open(f))["turns"])
WIN = (("9-18", range(9, 19)), ("19-28", range(19, 29)))
CELLS = ("T4|improve", "T4|repair", "T1pub|improve", "T1pub|repair")
EPS = 1e-12


def se(v):
    if not v: return (float("nan"),) * 2
    n = len(v); m = sum(v) / n
    return m, (math.sqrt(sum((a - m) ** 2 for a in v) / (n - 1) / n) if n > 1 else float("nan"))


def quarter(s, x, y):
    nc, nr = s["grid_cols"], s["grid_rows"]
    u, v = float(x) / s["Lx_mm"] * nc, float(y) / s["Ly_mm"] * nr
    c, r = min(max(int(u), 0), nc - 1), min(max(int(v), 0), nr - 1)
    return chr(65 + c) + str(r + 1) + "/" + ("N" if v - r >= .5 else "S") + ("E" if u - c >= .5 else "W")


def desc(s, d):
    x = K.disc(d)
    return json.dumps((sorted(x["mats"].items()), sorted(x["rots"].items()))), {n: quarter(s, *p[:2]) for n, p in x["pos"].items()}, K.cls_of(x)


LOGRET = {}
for l in open(RUN + "/logs/train_gpk.log", errors="replace"):
    m = re.search(r"step:(\d+) - ", l); q = re.search(r"gpk_pool/retired_now:([\d.]+)", l)
    if m and q: LOGRET[int(m.group(1))] = int(float(q.group(1)))

VIS = []          # one per bridge visit, updates 9-28
W = {}            # per update: weights
for st in range(9, 29):
    r = REC[st]
    pg = r["coef_abs"]["pg_on"] + r["coef_abs"].get("pg_off", 0.0)
    w = C(); turns = []
    for x in r["guided"]:
        if not x["admit"]: continue
        kind = x["cell"] + ("|chain" if x.get("chain") else "")
        for t in (x["turns"] or [x]):
            if t.get("mfc") is None or t.get("w_mean") is None: continue
            w[kind] += abs(t["A_g"]) * t["mfc"] * t["w_mean"] * (t.get("rho") or 1.0) / r["Z_PG"]
            turns.append((kind, t.get("turn", 0), t["mfc"], t["r_mean"], t["r_clip_share"]))
    W[st] = {"pg": pg, "off": r["coef_abs"].get("pg_off", 0.0), "w": dict(w), "turns": turns}
    g = dd(list)
    for t in r["trajectories"]:
        if t["half"] == "bridge": g[t["uid"]].append(t)
    adm = {(x["cell"], x["prefix_id"], x["gid"]): x for x in r["guided"]}
    for uid, ts in g.items():
        on = [t for t in ts if t["guided"] is None and not t["u_left_out"]]
        off = [t for t in ts if t["guided"] is not None and not t["u_left_out"]]
        c0, pid = ts[0]["cell"], ts[0]["prefix_id"]
        v = {"step": st, "uid": uid, "cell": c0, "pid": pid, "n_on": len(on), "G_on": [t["G"] for t in on], "D_on": [t["D"] for t in on], "mfail_on": [t["mfail"] for t in on],
             "off": [{"G": t["G"], "D": t["D"], "gid": t["gid"], "chain": t["chain"], "admit": adm[(c0, pid, t["gid"])]["admit"], "why": adm[(c0, pid, t["gid"])]["why"]} for t in off],
             "sess": [t["sess"] for t in on], "retired": False}
        if off and on and any(t["G"] > 0 and abs(t["D"]) <= EPS for t in off):
            cg = [t for t in off if t["chain"]]
            if cg: n = sum(not t["mfail"] and abs(t["D"]) <= EPS and t["G"] >= cg[0]["G"] - EPS for t in on)
            elif c0.endswith("improve"):
                q = dd(list)
                for t in off: q[t["guided"]].append(t["G"] + t["D"])
                bar = sum(sum(a) / len(a) for a in q.values()) / len(q)
                n = sum(not t["mfail"] and t["G"] + t["D"] >= bar for t in on)
            else: n = sum(not t["mfail"] and t["G"] > 0 for t in on)
            v["n_match"], v["retired"] = n, n >= 2
        e = POOL.get(pid)
        if e and e.get("chain"):
            ch = next(c for c in e["chain"] if c["gid"] == off[0]["chain"]) if off else e["chain"][0]
            v.update(L=ch["L"], start=e["start_kind"], cg=ch["gid"])
            fin = T[ch["tids"][-1]]["env"]; v["fin_feas"] = fin["feasible"]; S = []
            for t in on:
                Lg = [json.loads(a) for a in open(f"{RUN}/rollouts_gpk/step{st:05d}/{uid}__s{t['sess']}.jsonl") if a.strip()]
                h = Lg[0]; spec = h["problem"]["spec"]; at = int((h.get("branch") or {}).get("at_decision") or 0)
                sig0, near0, C0, new = False, False, set(), []
                for a in Lg:
                    n = a.get("node")
                    if a["type"] not in ("supplied", "decision") or not n: continue
                    s_, p_, c_ = desc(spec, n["design"]); ok = bool(n["result"]["feasible"]) and n["result"]["objective"] is not None
                    if a["type"] == "supplied" or a["t"] < at:
                        if ok: C0.add(c_)
                        sig0 |= s_ == fin["sig"]; near0 |= c_ == fin["class"] or (s_ == fin["sig"] and p_ == fin["places"])
                    else: new.append((s_, p_, c_, ok))
                fe = [z for z in new if z[3]]
                S.append({"t1": any(z[2] == fin["class"] or (z[0] == fin["sig"] and z[1] == fin["places"]) for z in fe), "sig": any(z[0] == fin["sig"] for z in fe),
                          "t2": any(z[0] == fin["sig"] or z[2] not in C0 for z in fe), "n": len(new), "nf": len(fe)})
                v["sig0"], v["near0"] = sig0, near0
            v["reach"] = S
        VIS.append(v)
json.dump(VIS, open(OUT + "/bridge_visits.json", "w")); json.dump(W, open(OUT + "/weights.json", "w"))

# the re-implemented quarter / signature against the build's own stored ones
ok = n = 0
for tid in list(T)[:60]:
    env = T[tid]["env"]
    if env.get("refusal") or not os.path.exists(env["log"]): continue
    Lg = [json.loads(a) for a in open(env["log"]) if a.strip()]
    d = next((a["node"]["design"] for a in Lg if a.get("node") and a["node"]["id"] == env["node"]), None)
    if d is None: continue
    s_, p_, c_ = desc(Lg[0]["problem"]["spec"], d); n += 1; ok += s_ == env["sig"] and p_ == env["places"] and c_ == env["class"]
print(f"class / signature / quarters equal to the build's stored values: {ok} of {n}")
print("retired: recomputed vs log per update", {st: (sum(v["retired"] for v in VIS if v["step"] == st), LOGRET.get(st)) for st in range(9, 29)})
print("sum of guided weights / pg_off per update", {st: round(sum(W[st]["w"].values()) / W[st]["off"], 4) if W[st]["off"] else None for st in W})

CH = [v for v in VIS if v["cell"] == "T4|improve"]
print("\n## 3a T4|improve\n| update | visits | drawn L 1/2/3/4 | drawn s_0 / 9B / 27B | admitted | adm. L 1/2/3/4 | adm. s_0 / 9B / 27B | chain share of PG weight % | all guided % | ratio mean | clipped % | retired |\n|" + "---|" * 12)
def line(name, vs, sts):
    a = [v for v in vs if v["off"] and v["off"][0]["admit"]]
    f = lambda q: "/".join(str(sum(v["L"] == i for v in q)) for i in (1, 2, 3, 4)); k = lambda q: " / ".join(str(sum(v["start"] == s for v in q)) for s in ("s0", "9B state", "27B state"))
    t = [x for s in sts for x in W[s]["turns"] if x[0].endswith("chain")]; m = sum(x[2] for x in t) or 1
    pg = sum(W[s]["pg"] for s in sts)
    print(f"| {name} | {len(vs)} | {f(vs)} | {k(vs)} | {len(a)} | {f(a)} | {k(a)} | {100 * sum(W[s]['w'].get('T4|improve|chain', 0) for s in sts) / pg:.2f} | {100 * sum(W[s]['off'] for s in sts) / pg:.2f} | "
          f"{sum(x[2] * x[3] for x in t) / m:.4f} | {100 * sum(x[2] * x[4] for x in t) / m:.1f} | {sum(v['retired'] for v in vs)} |")
for st in range(9, 29): line(st, [v for v in CH if v["step"] == st], [st])
for nme, w in WIN: line(nme, [v for v in CH if v["step"] in w], list(w))
print("\nnot admitted, why:", {nme: dict(C(v["off"][0]["why"] for v in CH if v["step"] in w and v["off"] and not v["off"][0]["admit"])) for nme, w in WIN})
print("\n| turn | " + " | ".join(f"{n}: rows, tokens, mean, clipped" for n, _ in WIN) + " |\n|---|---|---|")
for j in range(4):
    c = []
    for _n, w in WIN:
        t = [x for s in w for x in W[s]["turns"] if x[0].endswith("chain") and x[1] == j]; m = sum(x[2] for x in t)
        c.append(f"{len(t)}, {m}, {sum(x[2] * x[3] for x in t) / m:.4f}, {100 * sum(x[2] * x[4] for x in t) / m:.1f} %" if m else "0")
    print(f"| {j + 1} | " + " | ".join(c) + " |")
print("distinct entries drawn", len({v["pid"] for v in CH}), "| retired", len({v["pid"] for v in CH if v["retired"]}), "of", sum(1 for e in POOL.values() if e.get("chain")), "| visits without a valued chain", sum(not v["off"] for v in CH))

print("\n## 3b class reach by unguided sessions\n| | 9-18 | 19-28 | difference |\n|---|---|---|---|")
sh = lambda v, k: sum(bool(s[k]) for s in v["reach"]) / len(v["reach"])
def cmp_(name, f, vs):
    a, b = [[f(v) for v in vs if v["step"] in w and v["n_on"]] for _n, w in WIN]; a, b = [[z for z in q if z is not None] for q in (a, b)]; x, y = se(a), se(b)
    print(f"| {name} | {x[0]:.3f} ({x[1]:.3f}), n {len(a)} | {y[0]:.3f} ({y[1]:.3f}), n {len(b)} | {y[0] - x[0]:+.3f} ({math.hypot(x[1], y[1]):.3f}) |")
pos = lambda v: sum(g > 0 for g in v["G_on"]) / v["n_on"]
geq = lambda v: sum(not m and abs(d) <= EPS and g >= v["off"][0]["G"] - EPS for g, d, m in zip(v["G_on"], v["D_on"], v["mfail_on"])) / v["n_on"] if v["off"] else None
for lab, vs in (("all visits", CH), ("start tree lacks the final sheets + rotations", [v for v in CH if not v.get("sig0")])):
    print(f"| **{lab}** | | | |")
    cmp_("share of unguided sessions with a feasible design in tier 1", lambda v: sh(v, "t1"), vs)
    cmp_("... same sheets + rotations", lambda v: sh(v, "sig"), vs)
    cmp_("... tier 2 or better (same sheets + rotations, or any class outside the start tree)", lambda v: sh(v, "t2"), vs)
    cmp_("visits with >= 1 session in tier 1", lambda v: float(sh(v, "t1") > 0), vs)
    cmp_("share of unguided sessions with G > 0", pos, vs)
    cmp_("share of unguided sessions clean with G >= the chain's G", geq, vs)
for lab, key in (("start", "start"), ("L", "L")):
    for val in sorted({v[key] for v in CH}, key=str):
        cmp_(f"tier 1 share, {lab} {val}", lambda v: sh(v, "t1"), [v for v in CH if v[key] == val])
both = [p for p in {v["pid"] for v in CH} if all(any(v["pid"] == p and v["step"] in w for v in CH) for _n, w in WIN)]
print(f"\nentries drawn in both windows: {len(both)}")
for nme, f in (("tier 1", lambda v: sh(v, "t1")), ("same sheets + rotations", lambda v: sh(v, "sig")), ("tier 2 or better", lambda v: sh(v, "t2")), ("G > 0", pos), ("G >= chain", geq)):
    q = []
    for p in both:
        m = [[f(v) for v in CH if v["pid"] == p and v["step"] in w] for _n, w in WIN]; m = [[z for z in x if z is not None] for x in m]
        if all(m): q.append(sum(m[1]) / len(m[1]) - sum(m[0]) / len(m[0]))
    print(f"  same entry, 19-28 minus 9-18, {nme}: {se(q)[0]:+.3f} ({se(q)[1]:.3f}), n {len(q)}")
print("visits whose start tree already holds the final sheets + rotations", {n: sum(bool(v.get("sig0")) for v in CH if v["step"] in w) for n, w in WIN}, "tier 1", {n: sum(bool(v.get("near0")) for v in CH if v["step"] in w) for n, w in WIN}, "chain end infeasible", sum(not v.get("fin_feas", True) for v in CH))

print("\n## 3c other cells\n| cell | updates | visits | guided rows | admitted | not admitted, why | weight % of PG | ratio mean | clipped % | retired | unguided G > 0 (se over visits) | unguided G >= best guided G |\n|" + "---|" * 12)
for c in CELLS[1:]:
    for nme, w in WIN:
        vs = [v for v in VIS if v["cell"] == c and v["step"] in w]; o = [x for s in w for x in REC[s]["guided"] if x["cell"] == c]
        t = [x for s in w for x in W[s]["turns"] if x[0] == c]; m = sum(x[2] for x in t) or float("nan")
        gg = [sum(g >= max(x["G"] for x in v["off"]) - EPS and g > 0 for g in v["G_on"]) / v["n_on"] for v in vs if v["off"] and v["n_on"] and max(x["G"] for x in v["off"]) > 0]
        p = se([pos(v) for v in vs if v["n_on"]]); q = se(gg)
        print(f"| {c} | {nme} | {len(vs)} | {len(o)} | {sum(x['admit'] for x in o)} | {dict(C(x['why'] for x in o if not x['admit']))} | {100 * sum(W[s]['w'].get(c, 0) for s in w) / sum(W[s]['pg'] for s in w):.2f} | "
              f"{sum(x[2] * x[3] for x in t) / m:.4f} | {100 * sum(x[2] * x[4] for x in t) / m:.1f} | {sum(v['retired'] for v in vs)} | {p[0]:.3f} ({p[1]:.3f}) | {q[0]:.3f} ({q[1]:.3f}), n {len(gg)} |")
print("\n| update | " + " | ".join(f"{c}: visits, guided, admitted, weight %, retired" for c in CELLS[1:]) + " |\n|---|---|---|---|")
for st in range(9, 29):
    r_ = []
    for c in CELLS[1:]:
        vs = [v for v in VIS if v["cell"] == c and v["step"] == st]; o = [x for x in REC[st]["guided"] if x["cell"] == c]
        r_.append(f"{len(vs)}, {len(o)}, {sum(x['admit'] for x in o)}, {100 * W[st]['w'].get(c, 0) / W[st]['pg']:.2f}, {sum(v['retired'] for v in vs)}")
    print(f"| {st} | " + " | ".join(r_) + " |")

print("\n## 4 held-aside states (fixed_27b.jsonl)", dict(C(e["cell"] for e in F27.values())))
brg = {t["prefix_id"] for r in REC.values() for t in r["trajectories"] if t["half"] == "bridge"}; print("held-aside states ever drawn as bridge starts:", len(brg & set(F27)))
print("| cell | updates | groups | states | sessions | rows with an advantage in the PG | mean G (se over groups) | G > 0 |\n|" + "---|" * 8)
for c in ("T4|improve", "T4|repair"):
    H = [(st, t) for st in range(1, 29) for t in REC[st]["trajectories"] if t["cell"] == c and t["half"] == "fixed" and t["prefix_id"] in F27 and not t["u_left_out"]]
    M = {}
    for nme, w in (("1-8", range(1, 9)),) + WIN:
        g = dd(list)
        for st, t in H:
            if st in w: g[(st, t["uid"])].append(t)
        a = se([sum(t["G"] for t in v) / len(v) for v in g.values()]); b = se([sum(t["G"] > 0 for t in v) / len(v) for v in g.values()]); z = [t for v in g.values() for t in v]
        for v in g.values(): M.setdefault(v[0]["prefix_id"], {}).setdefault(nme, []).append(sum(t["G"] for t in v) / len(v))
        print(f"| {c} | {nme} | {len(g)} | {len({t['prefix_id'] for t in z})} | {len(z)} | {sum(bool(t['A']) for t in z)} | {a[0]:.3f} ({a[1]:.3f}) | {b[0]:.3f} ({b[1]:.3f}) |")
    for x, y in (("9-18", "19-28"), ("1-8", "19-28")):
        q = [sum(m[y]) / len(m[y]) - sum(m[x]) / len(m[x]) for m in M.values() if x in m and y in m]
        print(f"  {c}: same state, {y} minus {x}, mean G {se(q)[0]:+.3f} ({se(q)[1]:.3f}), states {len(q)}")

print("\n## notes")
print("guided records with n_sess", {n: dict(C((x["cell"], x["n_sess"]) for s in w for x in REC[s]["guided"])) for n, w in WIN})
LAST = {c: max([st for st in range(1, 29) for t in REC[st]["trajectories"] if t["cell"] == c and t["half"] == "bridge"], default=None) for c in CELLS}
print("last update with a bridge visit", LAST, "| bridge entries in the pool", dict(C(e["cell"] for e in POOL.values())), "| distinct bridge entries drawn, updates 1-28",
      {c: len({t["prefix_id"] for st in range(1, 29) for t in REC[st]["trajectories"] if t["cell"] == c and t["half"] == "bridge" and t["prefix_id"] in POOL}) for c in CELLS})
vis = lambda w: [v for v in CH if v["step"] in w]
print("chain visits at entries drawn once / twice / more in 9-28", dict(C(C(v["pid"] for v in CH).values())))
print("chain entries retired at their first visit", sum(1 for p in {v["pid"] for v in CH} if min((v for v in CH if v["pid"] == p), key=lambda v: v["step"])["retired"]))
print("best unguided G is 0 at an admitted chain", {n: sum(max(v["G_on"]) <= 0 for v in vis(w) if v["off"][0]["admit"]) for n, w in WIN})
print("unguided T4|improve bridge sessions unclean", {n: round(sum(sum(v["mfail_on"]) for v in vis(w)) / sum(v["n_on"] for v in vis(w)), 3) for n, w in WIN})
import statistics
try:
    import subprocess
    code = "import torch,sys;d=torch.load(sys.argv[1],weights_only=False);\nimport json\ndef f(x):\n  if isinstance(x,dict):\n    if 'retired' in x: return x['retired']\n    for v in x.values():\n      r=f(v)\n      if r is not None: return r\n  if isinstance(x,(list,tuple)):\n    for v in x:\n      r=f(v)\n      if r is not None: return r\nprint(json.dumps(sorted(f(d) or [])))"
    o = subprocess.run(["/project/community/wxu2/envs/verl/bin/python", "-c", code, RUN + "/ckpt_gpk/global_step_28/data.pt"], capture_output=True, text=True, timeout=200)
    ret = set(json.loads(o.stdout.strip().splitlines()[-1]))
    print("retired set in checkpoint 28 (data.pt)", len(ret), "| of the current pool's entries by cell", dict(C(POOL[p]["cell"] for p in ret if p in POOL)), "| not in the current pool", sum(p not in POOL for p in ret))
except Exception as e:                                                       # noqa: BLE001
    print("data.pt not read:", repr(e)[:300], (o.stderr[-300:] if "o" in dir() else ""))
