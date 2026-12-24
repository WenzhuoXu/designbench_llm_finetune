"""vis.py: stored records only. (1) mpr1's mixed visits by cell, writer, chain length and calls; (2) the pool's composition;
(3) T4|improve: stage 14's pool and visits against mpr1's."""
import collections, hashlib, json, os, statistics as st, sys
R9 = "/project/community/wxu2/dopt_b1_9b"
B = R9 + "/mpr1_build"
Ct = collections.Counter
E = 1e-9
pool = [json.loads(l) for l in open(R9 + "/pool_mpr1/pool.jsonl")]
byid = {e["prefix_id"]: e for e in pool}
G2 = {g["gid"]: (e, g) for e in pool for g in e["chain"]}
# calls of the window of every verbatim chain: decisions upto0..upto1 of its log, charged calls
cand = {}
for d in ("enum", "enum2"):
    p = f"{B}/{d}/cands.jsonl"
    if os.path.exists(p):
        for l in open(p):
            c = json.loads(l)
            cand["mpr:" + hashlib.md5((c["state"] + "|" + "|".join(c["turns"])).encode()).hexdigest()[:20]] = c
charged = {}
def calls_of(log, a, b):
    if log not in charged:
        v = {}
        for l in open(log):
            r = json.loads(l)
            if r.get("type") == "decision":
                v[r["t"]] = int(r["outcome"].get("charged") or 0)
        charged[log] = v
    return sum(charged[log].get(t, 0) for t in range(a, b))
span = {}
for gid, (e, g) in G2.items():
    if g["writer"] == "27b_redraw":
        span[gid] = 1
    elif gid in cand:
        c = cand[gid]
        span[gid] = calls_of(c["log"], c["upto0"], c["upto1"])
    else:
        span[gid] = None
print("chains", len(G2), "span missing", sum(v is None for v in span.values()))
W = {"27b": "27B", "27b_redraw": "re-drawn", "flash": "Flash"}
CELLS = ("T4|improve", "T4|repair", "T1pub|repair", "T1pub|improve")
print("\n== pool: chains by cell, writer: turns L -> n ; calls -> n ; states")
for c in CELLS:
    for w in W:
        x = [gid for gid, (e, g) in G2.items() if e["cell"] == c and g["writer"] == w]
        print(c, W[w], len(x), "L", dict(sorted(Ct(G2[g][1]["L"] for g in x).items())), "calls", dict(sorted(Ct(str(span[g]) for g in x).items())),
              "states", len({G2[g][0]["prefix_id"] for g in x}), "calls>L", sum(1 for g in x if span[g] is not None and span[g] > G2[g][1]["L"]))
    es = [e for e in pool if e["cell"] == c]
    print(c, "states", len(es), "problems", len({e["problem_id"] for e in es}), "chains per state", dict(sorted(Ct(len(e["chain"]) for e in es).items())),
          "states whose longest chain is L", dict(sorted(Ct(max(g["L"] for g in e["chain"]) for e in es).items())),
          "states by writer set", dict(Ct("+".join(sorted({W[g["writer"]] for g in e["chain"]})) for e in es)))
    pr = collections.defaultdict(list)
    for e in es: pr[e["problem_id"]].append(e)
    ex = collections.defaultdict(float)
    for p, v in pr.items():
        for e in v:
            for g in e["chain"]: ex[(W[g["writer"]], g["L"])] += 1 / len(pr) / len(v) / len(e["chain"])
    print(c, "draw probability of (writer, L):", {f"{k[0]} L{k[1]}": round(v, 3) for k, v in sorted(ex.items())})

M = [json.loads(l) for l in open(R9 + "/mpr1/mpr_records.jsonl")]
print("\n== visits, updates", [m["step"] for m in M])
T = collections.defaultdict(Ct)
rows = []
for m in M:
    on = collections.defaultdict(list)
    for t in m["trajectories"]:
        if t.get("half") == "bridge" and t.get("guided") is None: on[t["prefix_id"]].append(t)
    for o in m["guided"]:
        gid = o["chain"]
        gid = gid["gid"] if isinstance(gid, dict) else gid
        e, g = G2[gid]
        sib = on[o["prefix_id"]]
        nm = sum(1 for t in sib if t.get("valued", True) and not t.get("mfail") and abs(t["D"]) <= 1e-12 and t["G"] >= g["G"] - 1e-12)
        ret = nm >= 2
        raw = [float((t.get("sgo_val") or {}).get("R") or 0.0) for t in sib if t.get("valued", True)]
        rows.append(dict(step=m["step"], cell=o["cell"], w=W[g["writer"]], L=g["L"], calls=span[gid], adm=o["admit"], ret=ret, nm=nm, n=len(sib), G=g["G"],
                         R=g["R"], mo=o["max_on"], raw=max(raw or [0]), at=e["calls"], src=e["tree_src"], best=max(x["R"] for x in e["chain"]), pid=o["prefix_id"]))
        for k in ((o["cell"], "all", "all"), (o["cell"], W[g["writer"]], g["L"]), ("all", W[g["writer"]], "all"), ("all", "all", f"L{g['L']}"), ("all", "all", f"calls {span[gid]}")):
            T[k].update(v=1, a=int(bool(o["admit"])), r=int(ret))
for k, v in sorted(T.items(), key=str): print(k, f"admitted {v['a']} / visited {v['v']}, retired at once {v['r']}")
print("one row per visit (cell writer L calls at-call G* max_on n_match/n raw R* raw max):")
for r in rows: print(r["step"], r["cell"], r["w"], r["src"], "L", r["L"], "calls", r["calls"], "at", r["at"], "G %.3f mo %.3f" % (r["G"], r["mo"]), f"{r['nm']}/{r['n']}", "R %.3f raw %.3f best %.3f" % (r["R"], r["raw"], r["best"]), "ADM" if r["adm"] else "", "RET" if r["ret"] else "")

# ---- stage 14
def q(x):
    x = sorted(x)
    return None if not x else "n %d q25 %.3f med %.3f q75 %.3f mean %.3f" % (len(x), x[len(x) // 4], st.median(x), x[3 * len(x) // 4], st.mean(x))
P14 = [json.loads(l) for l in open(R9 + "/pool_gpk1c/pool.jsonl")]
S14 = {e["prefix_id"]: e for e in P14 if e["cell"] == "T4|improve"}
def key(log, upto):
    h = hashlib.md5()
    n = 0
    for l in open(log):
        if not l.strip(): continue
        r = json.loads(l)
        if r["type"] == "header": h.update(r["problem_id"].encode())
        elif r["type"] == "supplied": h.update(str(r["node"]["key"]).encode())
        elif r["type"] == "decision":
            if n >= upto: break
            n += 1
            h.update(json.dumps([r["outcome"]["kind"], r.get("shown"), (r.get("node") or {}).get("key")]).encode())
    return h.hexdigest()
def ndec(log, upto_records):
    n = 0
    for i, l in enumerate(x for x in open(log) if x.strip()):
        if i >= upto_records: break
        n += json.loads(l)["type"] == "decision"
    return n
print("\n== T4|improve, stage 14's pool", len(S14), "states, problems", len({e["problem_id"] for e in S14.values()}))
k14 = {}
miss = Ct()
for pid, e in S14.items():
    lg = e["log"] if os.path.isabs(e["log"]) else R9 + "/pool_gpk1c/" + e["log"]
    if not os.path.exists(lg): miss["log missing"] += 1; continue
    k14[pid] = key(lg, int(e["upto"]))
print("log missing", dict(miss), "states also in pool_mpr1:", sum(k in byid for k in k14.values()))
Tn = json.load(open(B + "/enum/turns.json"))
allst = {t["state"]: t for t in Tn.values()}
print("states among the enumerated chain turns:", sum(k in allst for k in k14.values()))
x = [(S14[p], byid[k]) for p, k in k14.items() if k in byid]
print("matched states: stage 14 R_T", q([a["R_T"] for a, b in x]), "| best chain R", q([max(g["R"] for g in b["chain"]) for a, b in x]))
print("  best chain R below R_T:", sum(max(g["R"] for g in b["chain"]) < a["R_T"] - 1e-6 for a, b in x), "equal", sum(abs(max(g["R"] for g in b["chain"]) - a["R_T"]) <= 1e-6 for a, b in x), "writers", dict(Ct("+".join(sorted({W[g["writer"]] for g in b["chain"]})) for a, b in x)))
un = [k for k in k14.values() if k not in byid and k in allst]
print("  unmatched but enumerated: first-turn drop reason", dict(Ct(str(allst[k]["why"]) for k in un)))
print("start call: stage 14", q([e["calls"] for e in S14.values()]), "| mpr1", q([e["calls"] for e in pool if e["cell"] == "T4|improve"]))
print("start value sv: stage 14", q([e["sv"] for e in S14.values()]))
for w in W:
    es = [(e, g) for e, g in G2.values() if e["cell"] == "T4|improve" and g["writer"] == w]
    print("mpr1", W[w], "R", q([g["R"] for e, g in es]), "| G", q([g["G"] for e, g in es]), "| sv", q([e["sv"] for e, g in es]), "| call", q([e["calls"] for e, g in es]))
    for L in (1, 2, 3, 4): print("   L", L, "R", q([g["R"] for e, g in es if g["L"] == L]))
print("stage 14 R_T", q([e["R_T"] for e in S14.values()]))
R14 = [json.loads(l) for l in open(R9 + "/gpk1g/gpk_records.jsonl")]
def vis14(lo, hi):
    out = []
    for m in R14:
        if not lo <= m["step"] <= hi: continue
        raw, sv = collections.defaultdict(list), {}
        for t in m["trajectories"]:
            v = t.get("sgo_val") or {}
            if t.get("guided") is None and t.get("half") == "bridge" and v.get("R") is not None and not v.get("error"): raw[t["prefix_id"]].append(float(v["R"]))
        for p in {o["prefix_id"] for o in m["guided"] if o["cell"] == "T4|improve"}:
            if p in S14 and raw.get(p): out.append((S14[p], raw[p]))
    return out
for lo, hi in ((1, 1), (1, 6), (1, 29)):
    v = vis14(lo, hi)
    print(f"stage 14 updates {lo}-{hi}: visits (one per state and update) {len(v)}; R_T above best unguided {sum(e['R_T'] > max(r) + E for e, r in v)}, equal {sum(abs(e['R_T'] - max(r)) <= E for e, r in v)}; best unguided raw", q([max(r) for e, r in v]), "| R_T", q([e["R_T"] for e, r in v]), "| best unguided 0 in", sum(max(r) <= E for e, r in v),
          "| sibling share with R > 0", round(st.mean([sum(z > E for z in r) / len(r) for e, r in v]), 3))
    n2 = [(e, r) for e, r in v if sum(z >= e["R_T"] - E for z in r) >= 2]
    print("   two or more siblings at or above R_T:", len(n2))
r4 = [r for r in rows if r["cell"] == "T4|improve"]
print("mpr1 visits:", len(r4), "best on-policy raw", q([r["raw"] for r in r4]), "| R*", q([r["R"] for r in r4]), "| best stored chain of the state above best live:", sum(r["best"] > r["raw"] + E for r in r4), "| on 0:", sum(r["raw"] <= E for r in r4))
for w in W.values():
    z = [r for r in r4 if r["w"] == w]
    if z: print("  ", w, len(z), "live raw", q([r["raw"] for r in z]), "| R*", q([r["R"] for r in z]), "| at call", [r["at"] for r in z])
