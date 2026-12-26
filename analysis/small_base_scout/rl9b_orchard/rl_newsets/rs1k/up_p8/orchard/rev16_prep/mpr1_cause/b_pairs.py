"""b_pairs.py OUT.json: held-out episodes of mpr1g72 and of its start fcr1g17, same problem and seed. How often the first decision and the
class of the final incumbent differ, against the same rates between two seeds of one arm (independent draws of one policy)."""
import glob, importlib.util, itertools, json, math, os, re, sys, statistics as st
from collections import defaultdict
R = "/project/community/wxu2/dopt_b1_9b"
sys.path.insert(0, R + "/impl_rev16"); sys.path.insert(0, R + "/harness_rs1")
KIT = R + "/t4d1_score/t4rev/finn/t4d1"
sp = importlib.util.spec_from_file_location("kit", KIT + "/t4d1_score.py"); SC = importlib.util.module_from_spec(sp); sp.loader.exec_module(SC)
import hashlib
ARM = {"m": R + "/mpr1_eval/meas/runs/sft/episodes_%s/mpr1_qwen35_9b_g72", "f": R + "/fcr1_eval/meas/runs/sft/episodes_%s/fcr1_qwen35_9b_g17"}

def cls(fam, d):
    if d is None: return "none"
    if fam == "T4": return SC.cls_of(SC.disc(d))
    if fam == "T3":
        inst = [int(v) for v in d.get("installed") or []]
        mats = [m if i else "-" for m, i in zip(d.get("mat") or [], inst)]
        return hashlib.sha1(json.dumps([inst, mats, d.get("offset")], sort_keys=True).encode()).hexdigest()[:16]
    if fam == "T1pub":
        p = d.get("params") or {}
        return json.dumps(sorted((k, p[k]) for k in p if "_M_" in k))
    return None
CALL = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(([^()]*)\)")

def ep(fam, f):
    L = [json.loads(l) for l in open(f)]
    nodes, dirn = {}, str(((L[0].get("problem") or {}).get("objective") or {}).get("direction") or "min")
    for x in L:
        if isinstance(x.get("node"), dict): nodes[x["node"]["id"]] = x["node"]
    D = [x for x in L if x["type"] == "decision"]
    a = str((D[0]["outcome"] or {}).get("action_text") or (D[0].get("parsed") or {}).get("action") or D[0]["outcome"].get("kind"))
    ft = L[-1]; inc = ft.get("incumbent")
    pairs = [(v, x.split(",")[0].strip()) for v, x in CALL.findall(a) if v != "BUNDLE"]
    return {"first": a, "tar": frozenset(pairs), "verbs": frozenset(v for v, _ in pairs), "kind": D[0]["outcome"].get("kind"),
            "cls": cls(fam, (nodes.get(inc) or {}).get("design") if inc is not None else None), "obj": ft.get("incumbent_objective"), "S": (ft.get("score") or {}).get("S_B"),
            "max": dirn.startswith("max"), "ndesign": len(nodes), "nfirst": len(pairs), "think": bool(D[0].get("reply", {}).get("think_end") == "budget")}

E = {}
for fam in ("T4", "T1pub", "T3", "T2pub"):
    for a, p in ARM.items():
        for f in sorted(glob.glob(p % fam + "/*.jsonl")):
            pid, s = re.match(r"(.*)__s(\d+)\.jsonl", os.path.basename(f)).groups()
            E[fam, a, pid, int(s)] = ep(fam, f)
sc = {a: {(e["problem_id"], int(e["seed"])): e for e in json.load(open(p))} for a, p in (("m", R + "/mpr1_eval/tables/score_mpr1g72.json"), ("f", R + "/fcr1_eval/tables/score_fcr1g17.json"))}
def better(x, y):
    if x["obj"] is None or y["obj"] is None: return 0 if x["obj"] is y["obj"] else (1 if y["obj"] is None else -1)
    d = (x["obj"] - y["obj"]) * (1 if x["max"] else -1)
    return 0 if abs(d) <= 1e-9 * max(1.0, abs(x["obj"])) else (1 if d > 0 else -1)
out = {}
for fam in ("T4", "T1pub", "T3", "T2pub"):
    P = sorted({k[2] for k in E if k[0] == fam}); S = (0, 1, 2)
    def rate(pairs, q):
        # mean over problems of the problem's rate, se over problems
        by = defaultdict(list)
        for pid, x, y in pairs: by[pid].append(float(x[q] != y[q]))
        m = [sum(v) / len(v) for v in by.values()]
        return sum(m) / len(m), (st.stdev(m) / math.sqrt(len(m)) if len(m) > 1 else float("nan")), sum(len(v) for v in by.values())
    same = [(p, E[fam, "m", p, s], E[fam, "f", p, s]) for p in P for s in S if (fam, "m", p, s) in E and (fam, "f", p, s) in E]
    cross = [(p, E[fam, "m", p, s], E[fam, "f", p, t]) for p in P for s in S for t in S if s != t]
    ff = [(p, E[fam, "f", p, s], E[fam, "f", p, t]) for p in P for s, t in itertools.combinations(S, 2)]
    mm = [(p, E[fam, "m", p, s], E[fam, "m", p, t]) for p in P for s, t in itertools.combinations(S, 2)]
    print("==", fam, "problems", len(P), "pairs", len(same)); o = out[fam] = {}
    for q in ("first", "tar", "verbs", "cls"):
        if q == "cls" and fam == "T2pub": continue
        r = {n: rate(v, q) for n, v in (("same seed m-f", same), ("cross seed m-f", cross), ("f-f", ff), ("m-m", mm))}
        o[q] = r; print("  %-6s" % q, "  ".join("%s %.3f (%.3f, n %d)" % (n, *v) for n, v in r.items()))
    for lab, sel in (("all", lambda x, y: True), ("first differs", lambda x, y: x["first"] != y["first"]), ("class differs", lambda x, y: x["cls"] != y["cls"]), ("class same", lambda x, y: x["cls"] == y["cls"])):
        w = [(p, better(x, y), (x["S"] - y["S"]) if x["S"] is not None and y["S"] is not None else None) for p, x, y in same if sel(x, y)]
        ds = [d for _, _, d in w if d is not None]
        print("  %-14s n %d  final objective: mpr1 better %d, fcr1g17 better %d, equal %d; mean dS_40 %s" % (lab, len(w), sum(b > 0 for _, b, _ in w), sum(b < 0 for _, b, _ in w), sum(b == 0 for _, b, _ in w), "%.4f" % (sum(ds) / len(ds)) if ds else "-"))
        o["won|" + lab] = [len(w), sum(b > 0 for _, b, _ in w), sum(b < 0 for _, b, _ in w), sum(ds) / len(ds) if ds else None]
        if fam == "T4":
            z = [SC.split(sc["m"][p, s], sc["f"][p, s], "stage") for p in P for s in S if sel(E[fam, "m", p, s], E[fam, "f", p, s])]
            print("      finished S_40: mpr1 better %d, fcr1g17 better %d; mean d %.4f" % (sum(t[0] > 1e-9 for t in z), sum(t[0] < -1e-9 for t in z), sum(t[0] for t in z) / max(len(z), 1)))
    # seed-to-seed scatter of S_40 within one arm against the paired difference
    sd = lambda a: math.sqrt(sum(st.variance([E[fam, a, p, s]["S"] for s in S]) for p in P) / len(P))
    dv = [x["S"] - y["S"] for _, x, y in same]
    print("  S_40 sd between seeds: fcr1g17 %.4f mpr1 %.4f; sd of the same-seed difference %.4f (independent draws: %.4f)" % (sd("f"), sd("m"), math.sqrt(sum(st.variance([E[fam, 'm', p, s]['S'] - E[fam, 'f', p, s]['S'] for s in S]) for p in P) / len(P)), math.hypot(sd("f"), sd("m"))))
    # verbs of the first decision
    for a in "fm":
        c = defaultdict(int)
        for p in P:
            for s in S:
                for v in E[fam, a, p, s]["verbs"] or ["(" + str(E[fam, a, p, s]["kind"]) + ")"]: c[v] += 1
        print("  first-decision verbs", {"f": "fcr1g17", "m": "mpr1"}[a], dict(sorted(c.items(), key=lambda z: -z[1])), "mean calls in it %.2f" % st.mean(E[fam, a, p, s]["nfirst"] for p in P for s in S))
json.dump(out, open(sys.argv[1], "w"))
