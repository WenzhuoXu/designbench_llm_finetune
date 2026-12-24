"""s15_inv_agg.py TURNS_JSONL LCAP.json LCAP_T1I.json TREES.json [TREES.json ...] : tables of stage 15 inventory items 1-3 (stdlib)."""
import collections
import json
import sys

turnsf, capf, cap2f = sys.argv[1:4]
R = [r for f in sys.argv[4:] for r in json.load(open(f))]
cap = {c: v["cap"] for c, v in json.load(open(capf)).items() if "|" in c}
for c, v in json.load(open(cap2f)).items():
    if "|" in c and c not in cap:
        cap[c] = v["cap"]
print("caps", cap)
print("no stage file:", collections.Counter((r["set"], str(r.get("stop"))) for r in R if r.get("nostage") and not str(r.get("stop")).startswith("assigned")))
R = [r for r in R if not r.get("nostage")]
assert not [r for r in R if "error" in r]
ids = collections.Counter((r["set"][:3], r["root"]) for r in R)
print("roots", len(R), "duplicate root ids", sum(v > 1 for v in ids.values()))
G = {"s1": "Stream 1", "s2": "Stream 2", "s13_orch": "s13 Orchard", "s13_drc": "s13 drc"}
CE = ["T4|repair", "T4|improve", "T1pub|repair", "T1pub|improve", "T3|repair", "T3|improve"]
C = collections.Counter


def q(v, p):
    v = sorted(v)
    i = p * (len(v) - 1)
    a = int(i)
    return v[a] + (v[min(a + 1, len(v) - 1)] - v[a]) * (i - a)


def md(h, rows):
    print("\n| " + " | ".join(h) + " |\n|" + "---|" * len(h))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")


for r in R:
    r["cell"] = r["family"] + ("|improve" if r["start_imp"] else "|repair")
    br = {(w["stage"], b["b"]): b for w in r["windows"] for b in w["br"]}
    r["win"] = [br[(w["stage"], w["winner"])] | {"mode": w["mode"]} for w in r["windows"] if w["winner"] is not None]
    g = [b for b in r["win"] if b.get("gain")]
    r["crossed"] = any(b["mode"] == "crossing" for b in g)
    r["bas"] = [b for b in g if b["mode"] == "basin"]
    r["g_new"] = r["crossed"] or any(b["new"] for b in r["bas"])
    r["g_clean"] = r["crossed"] or any(b["new"] and b.get("clean") != 0 for b in r["bas"])
    r["g_unk"] = any(b["new"] and b.get("clean") is None for b in r["bas"]) and r["family"] != "T3"
    for x in r["rows"]:
        x["cell"] = r["family"] + "|" + x["phase"]
        x["pos"] = (x["k0"] - r["start_call"]) % r["H"] + 1
        x["set"], x["pid"], x["root"] = r["set"], r["pid"], r["root"]
        x["cleanrow"] = any(br[(s, b)].get("clean") != 0 for s, b, _ in x["for"])
        x["gate"] = r["family"] != "T1pub" or any(cc == 0 or br[(s, b)].get("t1_gate") for s, b, cc in x["for"])
rows = [x for r in R for x in r["rows"]]
W = [x for x in rows if x["win"]]

print("\n# item 1 roots")
t = []
for s in G:
    for c in CE:
        S = [r for r in R if r["set"] == s and r["cell"] == c]
        if not S:
            continue
        w = [x for r in S for x in r["rows"] if x["win"]]
        t.append([G[s], c, len(S), len({r["pid"] for r in S}), sum(len(r["windows"]) for r in S), sum(r["crossed"] for r in S) if "repair" in c else "-",
                  sum(any(b["new"] for b in r["bas"]) for r in S), sum(any(not b["new"] for b in r["bas"]) and not any(b["new"] for b in r["bas"]) for r in S), sum(r["g_new"] for r in S), sum(r["g_clean"] for r in S),
                  sum(x["phase"] == "repair" for x in w), sum(x["phase"] == "improve" for x in w), sum(x["cleanrow"] for x in w)])
md(["set", "start cell", "roots", "problems", "windows", "crossed", "new-basin gain", "gain only inside known classes", "roots with a gain", "of these clean", "chain turns: repair", "chain turns: improve", "of these clean"], t)
md(["cell of the turn"] + list(G.values()) + ["all", "problems", "of these clean", "all, plus chains of gaining branches that did not win"],
   [[c] + [sum(x["cell"] == c and x["set"] == s for x in W) for s in G] + [sum(x["cell"] == c for x in W), len({x["pid"] for x in W if x["cell"] == c}),
    sum(x["cell"] == c and x["cleanrow"] for x in W), sum(x["cell"] == c for x in rows)] for c in CE] +
   [["all"] + [sum(x["set"] == s for x in W) for s in G] + [len(W), "", sum(x["cleanrow"] for x in W), len(rows)]])
print("\nT1pub|improve rows of windows whose d_end changes M or >= 2 parameters:", sum(x["cell"] == "T1pub|improve" and x["gate"] for x in W), "of", sum(x["cell"] == "T1pub|improve" for x in W))
print("roots whose clean flag is unknown (finish not cached):", sum(r["g_unk"] for r in R))
print("chain length per gaining winning window:", {m + "|" + f: dict(sorted(C(b["chain"] for r in R if r["family"] == f for b in r["win"] if b.get("gain") and b["mode"] == m and b.get("new")).items())) for m in ("crossing", "basin") for f in ("T4", "T1pub", "T3")})
print("\n# by turn position in the window")
md(["set", "cell of the turn", "1", "2", "3", "4", "5", "6", "all"], [[n, c] + [sum(x["pos"] == i and x["cell"] == c and x["set"] in ss for x in W) or 0 for i in range(1, 7)] + [sum(x["cell"] == c and x["set"] in ss for x in W)]
   for n, ss in (("Stream 1", ("s1",)), ("Stream 2", ("s2",)), ("stage-13 roots (both)", ("s13_orch", "s13_drc"))) for c in CE if any(x["cell"] == c and x["set"] in ss for x in W)])

print("\n# item 2")
GR = (("Stream 1", ("s1",)), ("Stream 2", ("s2",)), ("stage-13 roots, Orchard", ("s13_orch",)), ("stage-13 roots, drc", ("s13_drc",)), ("all", tuple(G)))
t, tt = [], []
for c in CE:
    for n, ss in GR:
        X = [x for x in W if x["cell"] == c and x["set"] in ss]
        if not X:
            continue
        v = [x["think"] for x in X]
        cl = [x["think"] for x in X if not x["budget"]]
        k = [x for x in X if not x["budget"] and x["think"] <= cap[c]]
        t.append([c, n, len(X), " / ".join(f"{q(v, p):.0f}" for p in (.25, .5, .75)), " / ".join(f"{q(cl, p):.0f}" for p in (.25, .5, .75)) if cl else "-",
                  f"{sum(x['budget'] for x in X)} ({sum(x['budget'] for x in X) / len(X):.2f})", f"{cap[c]:.0f}", f"{len(k)} ({len(k) / len(X):.2f})", len(X) - len(k), len({x["pid"] for x in k})])
md(["cell of the turn", "set", "chain turns", "think q25 / q50 / q75", "same, naturally closed only", "ended at the think budget", "cap", "kept verbatim", "to re-draw", "problems with a kept turn"], t)
v = [x["think"] for x in W]
kp = lambda x: not x["budget"] and x["think"] <= cap[x["cell"]]
print("all: kept", sum(map(kp, W)), "of", len(W), "budget", sum(x["budget"] for x in W), "| plus non-winning gaining branches: kept", sum(map(kp, rows)), "of", len(rows))
full = C()
for r in R:
    for b in r["win"]:
        pass
    ww = [x for x in r["rows"] if x["win"]]
    if ww:
        full[(r["cell"], all(map(kp, ww)))] += 1
print("roots whose every chain turn is kept verbatim:", {c: f"{full[(c, True)]} of {full[(c, True)] + full[(c, False)]}" for c in CE})

print("\n# item 3")
BI = ((0, 0), (1, 4), (5, 10), (11, 20), (21, 40))
md(["cell of the turn", "set"] + [f"{a}-{b}" if a != b else "0" for a, b in BI] + ["designs in the table q25 / q50 / q75", "max"],
   [[c, n] + [sum(a <= x["k0"] <= b for x in X) for a, b in BI] + [" / ".join(f"{q([x['designs'] for x in X], p):.0f}" for p in (.25, .5, .75)), max(x["designs"] for x in X)]
    for c in CE for n, ss in GR for X in [[x for x in W if x["cell"] == c and x["set"] in ss]] if X])
print("k_used", C(str(x["ctx"][0]) for x in W).most_common(6))
md(["root start call", "set"] + [f"{a}-{b}" if a != b else "0" for a, b in BI], [[c, n] + [sum(a <= r["start_call"] <= b for r in S) for a, b in BI]
   for c in CE for n, ss in GR[:4] for S in [[r for r in R if r["cell"] == c and r["set"] in ss and any(x["win"] for x in r["rows"])]] if S])

print("\n# stage-14 bridge windows (turns.jsonl)")
src = {"cbd1_s1/s1": "s1", "gpk1_build/drc_s1": "s1", "sgo1_coll/s13": "s13_orch", "gpk1_build/drc_s13": "s13_drc", "cbd1_s2/s2": "s2"}
T = [json.loads(l) for l in open(turnsf)]
idx = {(r["set"], r["root"]): r for r in R}
t = []
for c in CE[:4]:
    E = [e for e in T if e["cell"] == c]
    n = nw = kv = kw = miss = 0
    for e in E:
        r = idx.get((src[e["tree_src"]], e["root_id"]))
        if r is None:
            miss += 1
            continue
        c0 = r["start_call"] + (e["tree_stage"] - 1) * r["H"]          # the window's own turns only (each stage = H calls)
        X = [x for x in r["rows"] if x["k0"] >= c0 and any(s == e["tree_stage"] and b == e["t_branch"] for s, b, _ in x["for"])]
        n += len(X)
        nw += sum(x["win"] for x in X)
        kv += sum(map(kp, X))
        kw += bool(X)
    t.append([c, len(E), len({e["problem_id"] for e in E}), len({(e["tree_src"], e["root_id"]) for e in E}), kw, n, nw, kv, miss])
md(["cell", "admitted windows", "problems", "roots", "windows with a chain here", "chain turns", "of these on the winning trajectory", "kept verbatim", "root not found"], t)

print("\n# item 2, second stored source of fcr1g17's think lengths (sgo1 + sgo1L update 1)")
cap2 = {c: v for c, v in json.load(open(cap2f)).items() if "|" in c}
cap1 = {c: v for c, v in json.load(open(capf)).items() if "|" in c}
md(["cell", "fcr1 update 18: closed replies", "cap", "kept", "sgo1 + sgo1L update 1: closed first replies", "cap", "kept"],
   [[c] + [y for k in (cap1.get(c), cap2.get(c)) for y in ((k["closed"], f"{k['cap']:.0f}", sum(x["cell"] == c and not x["budget"] and x["think"] <= k["cap"] for x in W)) if k else ("0", "not stored", "-"))] for c in CE])

if len(sys.argv) > 4 and __import__("os").environ.get("S4_TURNS"):
    S4 = [json.loads(l) for l in open(__import__("os").environ["S4_TURNS"])]
    mine = {(x["root"], x["designs"]) for x in W if x["set"] == "s1"}
    s1 = [e for e in S4 if e["stream"] == "s1"]
    print("\n# check against cbd1_s4/turns.jsonl (Stream 1 causal turns):", len(s1), "turns; labels", C(e.get("label") for e in s1),
          "; also in this count", C((e["family"], e.get("label"), (e["root"], e["node"]) in mine) for e in s1))

print("\n# gate 3 labels of the chain turns (winning trajectories)")
D3 = ("advance", "cross", "post", "class", "backtrack")
D1 = ("bundle", "lfull", "one_unknown")
md(["cell", "chain turns"] + list(D3) + ["bundle", "one parameter, O raised", "one parameter, O not cached", "polish (dropped)", "rows after the filter", "of these kept verbatim", "to re-draw", "problems"],
   [[c, len(X)] + [L[k] for k in D3 + D1 + ("polish",)] + [len(Y), f"{sum(map(kp, Y))} ({sum(map(kp, Y)) / len(Y):.2f})", len(Y) - sum(map(kp, Y)), len({x["pid"] for x in Y})]
    for c in CE for X in [[x for x in W if x["cell"] == c]] for L in [C(x["label"] for x in X)] for Y in [[x for x in X if x["label"] != "polish"]]])
Y = [x for x in W if x["label"] != "polish"]
print("all rows", len(Y), "kept", sum(map(kp, Y)), "budget", sum(x["budget"] for x in Y), "clean", sum(x["cleanrow"] for x in Y),
      "| only the five named labels", sum(x["label"] in D3 for x in W), "kept", sum(kp(x) for x in W if x["label"] in D3))
md(["cell"] + [n for n, _ in GR] + [f"call {a}-{b}" if a != b else "call 0" for a, b in BI] + ["think q25 / q50 / q75", "ended at the budget"],
   [[c] + [sum(x["set"] in ss for x in X) for _, ss in GR] + [sum(a <= x["k0"] <= b for x in X) for a, b in BI] +
    [" / ".join(f"{q([x['think'] for x in X], p):.0f}" for p in (.25, .5, .75)), f"{sum(x['budget'] for x in X)} ({sum(x['budget'] for x in X) / len(X):.2f})"]
    for c in CE for X in [[x for x in Y if x["cell"] == c]]])
if __import__("os").environ.get("S4_TURNS"):
    s4 = {(e["root"], e["node"]): e["label"] for e in s1}
    judged = {e["root"] for e in s1}
    X = [x for x in W if x["set"] == "s1"]
    print("against cbd1_s4, node by node: same label", sum(s4.get((x["root"], x["node"])) == x["label"] for x in X),
          "; differ", C((x["cell"], s4[(x["root"], x["node"])], x["label"]) for x in X if (x["root"], x["node"]) in s4 and s4[(x["root"], x["node"])] != x["label"]),
          "; only here, no polish, root judged there", C((x["cell"], x["label"]) for x in X if x["label"] != "polish" and x["root"] in judged and (x["root"], x["node"]) not in s4),
          "; only here, no polish, root not judged there", sum(x["label"] != "polish" and x["root"] not in judged for x in X),
          "; polish here", sum(x["label"] == "polish" for x in X), "; only there", len(set(s4) - {(x["root"], x["node"]) for x in X}))
