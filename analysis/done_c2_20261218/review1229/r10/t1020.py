"""Review 12-29, Tasks 10.18 + 10.20 R1 (interim): Job 4's 24 T4 training boards beside the 10 held-out boards, per line.

The stored records differ in objective.q_scale: held-out (data/T4.jsonl) 'log', Job 4's training file none = 'linear'.
Every q here is therefore computed on both scales for both sides (dopt.score.q_of / readout_d.episode with
objective.q_scale set); witnesses unchanged.  A board whose better level is <= 0 has no log scale: left out of log
aggregates and named.
Per episode, from task42.py (unchanged): cost, spreader count of the design held at call 40, spacing refusals after the first
feasible call, finisher file.  Finished cost = min(raw, finisher end_format_r2 when feasible) (score_c2.py rule).
Aggregates: board means over the seeds present, averaged over boards; se boards = sd(board means)/sqrt(boards); se seeds
= sd(three per-seed means)/sqrt(3), only where every board has a value for all three seeds.  Cost and spreader count
are over episodes holding a feasible design at call 40 (others counted).
usage: PYTHONPATH=code/pair3k:code:HARNESS python t1020.py CONFIG.json OUT_PREFIX
"""
import collections, copy, json, math, statistics, sys
import readout_d as R
from dopt.score import q_of

C = json.load(open(sys.argv[1]))
rd = lambda p: {r["problem_id"]: r for r in (json.loads(l) for l in open(p) if l.strip())}
PR = {"train": rd(C["train"]), "ho": rd(C["heldout"])}
MB = json.load(open(C["members"]))
mean = lambda xs: sum(xs) / len(xs)
se = lambda xs: statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else None
wit = lambda w: float(w["objective"]) if isinstance(w, dict) else float(w)
nn = lambda p: int(p["group_id"].rsplit("/n", 1)[1])
SEEDS = (0, 1, 2)
stored = {sd: collections.Counter(p["objective"].get("q_scale", "linear") for p in PR[sd].values()) for sd in PR}
nolog = sorted(p for sd in PR for p, r in PR[sd].items() if wit(r["witnesses_private"]["better"]) <= 0)


def scaled(p, s):
    q = copy.deepcopy(p); q["objective"]["q_scale"] = s
    return q


E = {}
for sd in ("train", "ho"):
    for ln, spec in C["lines"][sd].items():
        D = E.setdefault(sd, {}).setdefault(ln, {})
        for t in spec["task42"]:
            for r in json.load(open(t))[ln]:
                pid = "T4_board_" + r["board"]; s = r["seed"]; prob = PR[sd][pid]
                assert (pid, s) not in D
                raw = r["at_B"]["cost"] if r["at_B"] else None
                fin = raw
                if raw is not None:
                    ef = json.load(open(r["fin_file"])).get("end_format_r2") or {}
                    if ef.get("feasible") and ef.get("objective") is not None:
                        fin = min(raw, float(ef["objective"]))
                x = {"cost": raw, "fcost": fin, "spr": r["at_B"]["n_spreader"] if raw is not None else None,
                     "spac": r["refused_post"].get("spacing", 0) if r["ffc"] is not None else None,
                     "at_better": float(fin is not None and fin <= wit(prob["witnesses_private"]["better"]) * (1 + 1e-9))}
                for sc in ("log", "linear"):
                    if sc == "log" and pid in nolog:
                        x["S_log"] = x["q_log"] = x["f_log"] = None; continue
                    pp = scaled(prob, sc)
                    e = R.episode(spec["episodes"] % (r["board"], s), pp)
                    x["S_" + sc] = e["S_B"]; x["q_" + sc] = e["q"][e["B"]]
                    x["f_" + sc] = q_of(fin, True, pp) if fin is not None else 0.0
                    if sc == prob["objective"].get("q_scale", "linear"):
                        assert abs(e["q"][e["B"]] - r["q_B_raw"]) < 1e-9 and abs(x["f_" + sc] - r["q_B_fin"]) < 1e-9, (sd, ln, pid, s)
                D[(pid, s)] = x
K = ("S_log", "q_log", "f_log", "S_linear", "q_linear", "f_linear", "cost", "spr", "spac")
LN = list(C["lines"]["train"]); PT = "base27b"
cells = set(E["train"][PT])


def agg(D, pids, k, cs=None):
    v = {(p, s): D[(p, s)][k] for p in pids for s in SEEDS if (p, s) in D and (cs is None or (p, s) in cs)}
    v = {a: b for a, b in v.items() if b is not None}
    bm = {p: mean([v[(p, s)] for s in SEEDS if (p, s) in v]) for p in pids if any((p, s) in v for s in SEEDS)}
    if not bm:
        return None
    full = all((p, s) in v for p in bm for s in SEEDS)
    return {"mean": mean(list(bm.values())), "se_b": se(list(bm.values())), "boards": len(bm), "episodes": len(v), "bm": bm,
            "se_s": se([mean([v[(p, s)] for p in bm]) for s in SEEDS]) if full else None}


def pair(sd, A, B, pids, k):
    d = {}
    for p in pids:
        v = [E[sd][A][(p, s)][k] - E[sd][B][(p, s)][k] for s in SEEDS if (p, s) in E[sd][A] and (p, s) in E[sd][B]
             and E[sd][A][(p, s)][k] is not None and E[sd][B][(p, s)][k] is not None]
        if v:
            d[p] = mean(v)
    x = list(d.values())
    return {"d": mean(x), "se": se(x), "boards": len(x), "up": sum(i > 0 for i in x), "down": sum(i < 0 for i in x)} if x else None


T, H = PR["train"], PR["ho"]
prov = [p for p in T if "job4_better" in T[p].get("relabel", {})]
G = collections.OrderedDict([("all 24", sorted(T)), ("15 stored-label", sorted(set(T) - set(prov))), ("9 provisional", sorted(prov)),
    ("n 4-6", [p for p in sorted(T) if nn(T[p]) < 7]), ("n 7", [p for p in sorted(T) if nn(T[p]) == 7]),
    ("n 4-6, stored", [p for p in sorted(T) if nn(T[p]) < 7 and p not in prov]), ("n 4-6, provisional", [p for p in sorted(T) if nn(T[p]) < 7 and p in prov]),
    ("n 7, stored", [p for p in sorted(T) if nn(T[p]) == 7 and p not in prov]), ("n 7, provisional", [p for p in sorted(T) if nn(T[p]) == 7 and p in prov]),
    ("in cs3's rows", [p for p in sorted(T) if p in MB["cs3_rows"]]), ("not in cs3's rows", [p for p in sorted(T) if p not in MB["cs3_rows"]])])
HG = collections.OrderedDict([("all 10", sorted(H)), ("n 5", [p for p in sorted(H) if nn(H[p]) == 5]), ("n 7", [p for p in sorted(H) if nn(H[p]) == 7])])
res = {"stored_q_scale": stored, "no_log_scale": nolog, "groups": {**G, **{"held-out " + k: v for k, v in HG.items()}}, "agg": {}, "pairs": {}, "episodes": {}}
f = lambda x: "-" if x is None else "%.3f (%s; %s)" % (x["mean"], "-" if x["se_b"] is None else "%.3f" % x["se_b"], "-" if x["se_s"] is None else "%.3f" % x["se_s"])
out = ["# Tables for Tasks 10.18 / 10.20 R1 (interim)", "", "stored q scale: training %s, held-out %s; no log scale (better <= 0): %s" % (dict(stored["train"]), dict(stored["ho"]), nolog), "",
       "base 27B training episodes finished: %d on %d boards" % (len(cells), len({p for p, _ in cells})), ""]


def label(p):
    w = p["witnesses_private"]["better"]
    c = w.get("source") or w.get("construction") or "?"
    if "job4" in c:
        g = c.split("(groups ")[-1].rstrip(")")
        return "provisional: best stored design, from " + g
    if "trainep" in c:
        return "stored model logs (finished)"
    if "ref_fmt" in c:
        return "search reference (finished)"
    return c.split(" of ")[-1].rsplit(" ", 1)[0] + " (finished)"


for sd, nm in (("train", "Training boards"), ("ho", "Held-out boards")):
    P = PR[sd]
    out += ["## %s: records" % nm, "", "| board | zone | n | ordinary $ | better $ | better from | cs3 rows | pool_pkb1 |", "|---|---|---|---|---|---|---|---|"]
    for p in sorted(P):
        w = P[p]["witnesses_private"]
        out.append("| %s | %s | %d | %.4g | %.4g | %s | %s | %s |" % (p[-4:], P[p]["group_id"].split("/")[1], nn(P[p]), wit(w["ordinary"]), wit(w["better"]), label(P[p]),
                   "yes" if p in MB["cs3_rows"] else "no", "yes" if p in MB["pool_pkb1"] else "no"))
    for ttl, ks, fm in (("log scale: raw S_40 / finished q_40", ("S_log", "f_log"), "%.3f"), ("linear scale: raw S_40 / finished q_40", ("S_linear", "f_linear"), "%.3f"),
                        ("raw cost at call 40 ($) / spreaders at call 40 / spacing refusals after first feasible", ("cost", "spr", "spac"), "%.2f")):
        out += ["", "%s, %s" % (nm, ttl), "", "| board | " + " | ".join(LN) + " |", "|---|" + "---|" * len(LN)]
        for p in sorted(P):
            row = []
            for ln in LN:
                a = [agg(E[sd][ln], [p], k) for k in ks]; n = sum((p, s) in E[sd][ln] for s in SEEDS)
                row.append(("not finished" if n == 0 else " / ".join("-" if x is None else fm % x["mean"] for x in a) + ("" if n == 3 else " (%d/3)" % n)))
            out.append("| %s | %s |" % (p[-4:], " | ".join(row)))
    out.append("")
hdr = ["| line | boards | episodes | S_40 log | finished q_40 log | S_40 lin | finished q_40 lin | raw cost $ | spreaders | spacing refusals | no feasible | finished at or below better |", "|" + "---|" * 12]


def rows(sd, pids, cs=None, lns=LN):
    r = []
    for ln in lns:
        D = E[sd][ln]; c = [(p, s) for p in pids for s in SEEDS if (p, s) in D and (cs is None or (p, s) in cs)]
        if not c:
            r.append("| %s | 0 | 0 |%s" % (ln, " - |" * 9)); continue
        a = {k: agg(D, pids, k, cs) for k in K}
        res["agg"].setdefault(sd, {}).setdefault("|".join(sorted(x[-4:] for x in pids)) + ("|27Bcells" if cs else ""), {})[ln] = a
        r.append("| %s | %d | %d | %s | %d | %d/%d |" % (ln, len({p for p, _ in c}), len(c),
                 " | ".join(f(a[k]) for k in ("S_log", "f_log", "S_linear", "f_linear", "cost", "spr", "spac")),
                 sum(D[x]["cost"] is None for x in c), sum(D[x]["at_better"] for x in c), len(c)))
    return r


out += ["## Totals: mean (se boards; se seeds)", ""]
for g, ps in G.items():
    out += ["Training, %s" % g, ""] + hdr + rows("train", ps) + [""]
    if any((p, s) in cells for p in ps for s in SEEDS):
        out += ["Training, %s, on base 27B's finished (board, seed) cells" % g, ""] + hdr + rows("train", ps, cells) + [""]
for g, ps in HG.items():
    out += ["Held-out, %s" % g, ""] + hdr + rows("ho", ps) + [""]
gg = lambda x, y: "-" if x is None or y is None or x["se_b"] is None else "%+.3f (%.3f)" % (x["mean"] - y["mean"], math.hypot(x["se_b"], y["se_b"]))
out += ["## Training - held-out (se over boards of both sides)", "", "| line | training side | " + " | ".join(K) + " |", "|---|---|" + "---|" * len(K)]
for ln in LN:
    for nm, ps, cs, hs in (("all its episodes vs all 10", G["all 24"], None, HG["all 10"]), ("27B's cells vs all 10", G["all 24"], cells, HG["all 10"]), ("n 7 vs held-out n 7", G["n 7"], None, HG["n 7"])):
        if ln == PT and nm.startswith("27B's"):
            continue
        out.append("| %s | %s | %s |" % (ln, nm, " | ".join(gg(agg(E["train"][ln], ps, k, cs), agg(E["ho"][ln], hs, k)) for k in K)))
p2 = lambda x: "-" if x is None else "%+.3f (%s) %d/%d" % (x["d"], "-" if x["se"] is None else "%.3f" % x["se"], x["up"], x["down"])
out += ["", "## Line - base 27B, paired per board on the same seeds: d (se boards) boards up/down", "", "| pair | quantity | training | held-out | training - held-out |", "|---|---|---|---|---|"]
for ln in LN:
    if ln == PT:
        continue
    for k in K:
        t, h = pair("train", ln, PT, G["all 24"], k), pair("ho", ln, PT, HG["all 10"], k)
        res["pairs"]["%s|%s" % (ln, k)] = {"train": t, "heldout": h}
        out.append("| %s | %s | %s | %s | %s |" % (ln, k, p2(t), p2(h), "-" if not t or not h or t["se"] is None else "%+.3f (%.3f)" % (t["d"] - h["d"], math.hypot(t["se"], h["se"]))))
res["episodes"] = {sd: {ln: {"%s__s%d" % c: x for c, x in D.items()} for ln, D in E[sd].items()} for sd in E}
json.dump(res, open(sys.argv[2] + ".json", "w"), indent=1)
open(sys.argv[2] + ".md", "w").write("\n".join(out) + "\n")
