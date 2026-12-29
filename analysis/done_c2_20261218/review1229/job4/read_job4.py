"""Job 4 reading (review 12-29, TASKS_round4.md): per line on the 24 T4 training boards, seeds 0-2.
Per episode: readout_d.episode (S_40, q, ffc) on the scoring problem file; finished q_40 from the line's score_c2.py
output (stored T4 finisher, hw mode, on the design held at call 40); finished S_40 = S_40 - .3 q_40 + .3 finished q_40.
Groups: all 24, n = 4/5/6/7 (pool_pkb1 component count), start phase (feasible at call 0 = the supplied start is
feasible, a board property); start type (round 8, Task 8.8), read from the episode's supplied design: repair = supplied
start infeasible; full-spreader = supplied start feasible with a sheet on every spreader region; other feasible = supplied
start feasible, not every region sheeted; and every n x start-type cell.  Pairs A - B: per-board mean over seeds, se over boards (sd/sqrt(boards)) and se over seeds
(sd of the three per-seed means over boards / sqrt(3)); (a)/(b) split by readout_d.split_ab, per board-seed.
Held-out side: per-board S_40 / q_40 of the same lines' stored held-out episodes on the record file (n = 7: 8 boards,
n = 5: 0024, 0091), finished q_40 where a score file is given.
usage: PYTHONPATH=code/pair3k:code:HARNESS python read_job4.py --problems P.jsonl --boards boards.json
       --line NAME=EPDIR[=SCORE.json] ... [--heldout NAME=EPDIR[=SCORE.json] ...] [--pair A:B ...] --out PREFIX
"""
import argparse, glob, hashlib, json, math, os, statistics
import readout_d as R

ap = argparse.ArgumentParser()
ap.add_argument("--problems", required=True); ap.add_argument("--boards", required=True)
ap.add_argument("--heldout-problems", default="data/T4.jsonl")
ap.add_argument("--line", action="append", default=[]); ap.add_argument("--heldout", action="append", default=[])
ap.add_argument("--pair", action="append", default=[]); ap.add_argument("--out", required=True)
a = ap.parse_args()
P = {json.loads(l)["problem_id"]: json.loads(l) for l in open(a.problems) if l.strip()}
BD = json.load(open(a.boards))["boards"]
HP = {json.loads(l)["problem_id"]: json.loads(l) for l in open(a.heldout_problems) if l.strip()}
SEEDS = (0, 1, 2)
mean = lambda xs: sum(xs) / len(xs) if xs else None
sd = lambda xs: statistics.stdev(xs) if len(xs) > 1 else None


def episodes(spec, probs, need_fin=True):
    parts = spec.split("=")
    name, edir, score = parts[0], parts[1], (parts[2] if len(parts) > 2 else None)
    fin = {}
    if score:
        for r in json.load(open(score))["episodes"]:
            fin[(r["problem_id"], int(r["seed"]))] = r["q40_fin"]
    E = {}
    for pid, prob in probs.items():
        for s in SEEDS:
            fs = glob.glob(os.path.join(edir, "%s__s%d.jsonl" % (pid, s)))
            assert len(fs) == 1, (name, pid, s, fs)
            last = json.loads(open(fs[0]).read().rstrip("\n").rsplit("\n", 1)[-1])
            assert last.get("type") == "footer" and not last.get("failed"), fs[0]
            e = R.episode(fs[0], prob)
            B = e["B"]
            dec = next(r for r in map(json.loads, open(fs[0])) if r.get("type") == "decision")
            ctx0 = hashlib.md5(json.dumps(dec.get("context"), sort_keys=True).encode()).hexdigest()
            sup = [r for r in map(json.loads, open(fs[0])) if r.get("type") == "supplied"]
            assert len(sup) == 1, (fs[0], len(sup))
            sp = sup[0]["node"]["design"]["spreader"]
            st = ("repair" if not sup[0]["node"]["result"]["feasible"] else
                  "full-spreader" if all(v is not None for v in sp.values()) else "other feasible")
            qf = fin.get((pid, s))
            if score and need_fin:
                assert qf is not None, (name, pid, s, "no finished row")
            E[(pid, s)] = {"e": e, "S": e["S_B"], "q40": e["q"][B], "ffc": e["ffc"], "feas0": e["q"][0] > 0, "ctx0": ctx0, "start": st,
                           "q40_fin": qf, "S_fin": (e["S_B"] - 0.3 * e["q"][B] + 0.3 * qf) if qf is not None else None}
    return name, E


def summ(E, pids):
    out = {}
    for k in ("S", "S_fin", "q40", "q40_fin"):
        vals = [E[(p, s)][k] for p in pids for s in SEEDS]
        if any(v is None for v in vals):
            out[k] = None; continue
        pb = [mean([E[(p, s)][k] for s in SEEDS]) for p in pids]
        ps = [mean([E[(p, s)][k] for p in pids]) for s in SEEDS]
        out[k] = {"mean": mean(vals), "se_boards": (sd(pb) / math.sqrt(len(pb))) if sd(pb) is not None else None,
                  "se_seeds": sd(ps) / math.sqrt(len(ps))}
    out["ever_feasible"] = mean([float(E[(p, s)]["ffc"] is not None) for p in pids for s in SEEDS])
    fc = [E[(p, s)]["ffc"] for p in pids for s in SEEDS if E[(p, s)]["ffc"] is not None]
    out["ffc_median"] = statistics.median(fc) if fc else None
    out["boards"] = len(pids)
    return out


def pair(EA, EB, pids):
    out = {}
    for k in ("S", "S_fin", "q40", "q40_fin", "a", "b"):
        def d(p, s):
            if k in ("a", "b"):
                ab = R.split_ab(EA[(p, s)]["e"], EB[(p, s)]["e"])
                return ab[0] if k == "a" else ab[1]
            x, y = EA[(p, s)][k], EB[(p, s)][k]
            return None if x is None or y is None else x - y
        vals = {(p, s): d(p, s) for p in pids for s in SEEDS}
        if any(v is None for v in vals.values()):
            out[k] = None; continue
        pb = [mean([vals[(p, s)] for s in SEEDS]) for p in pids]
        ps = [mean([vals[(p, s)] for p in pids]) for s in SEEDS]
        out[k] = {"d": mean(list(vals.values())), "se_boards": (sd(pb) / math.sqrt(len(pb))) if sd(pb) is not None else None,
                  "se_seeds": sd(ps) / math.sqrt(len(ps)), "W": sum(1 for x in pb if x > 0), "L": sum(1 for x in pb if x < 0)}
    out["per_board"] = {p: mean([EA[(p, s)]["S"] - EB[(p, s)]["S"] for s in SEEDS]) for p in pids}
    return out


L = dict(episodes(s, P) for s in a.line)
H = dict(episodes(s, HP, need_fin=False) for s in a.heldout)
pids = sorted(P)
feas0 = {p: L[next(iter(L))][(p, 0)]["feas0"] for p in pids}
for nm, E in L.items():                       # the start is supplied: feasibility at call 0 is a board property
    assert all(E[(p, s)]["feas0"] == feas0[p] for p in pids for s in SEEDS), nm
ctx = {nm: {k: v["ctx0"] for k, v in E.items()} for nm, E in L.items()}
first = next(iter(L))
res_ctx = {nm: sum(1 for k in ctx[first] if ctx[nm][k] == ctx[first][k]) for nm in L}
print("first-decision context md5 equal to %s's, of %d episodes:" % (first, len(ctx[first])), res_ctx)
G = {"all": pids}
for n in (4, 5, 6, 7):
    G["n%d" % n] = [p for p in pids if BD[p]["n"] == n]
G["start feasible"] = [p for p in pids if feas0[p]]
G["start infeasible"] = [p for p in pids if not feas0[p]]
stype = {p: L[first][(p, 0)]["start"] for p in pids}
for nm, E in L.items():
    assert all(E[(p, s)]["start"] == stype[p] for p in pids for s in SEEDS), nm
for t in ("repair", "full-spreader", "other feasible"):
    G["start " + t] = [p for p in pids if stype[p] == t]
for n in (4, 5, 6, 7):
    for t in ("repair", "full-spreader", "other feasible"):
        G["n%d x start %s" % (n, t)] = [p for p in pids if BD[p]["n"] == n and stype[p] == t]
for g in list(G):                              # every group again on the 15 boards with stored v4.2 labels only
    G[g + " [15 v4.2-labelled]"] = [p for p in G[g] if BD[p]["better"] is not None]
mism = [p for p in pids if (stype[p] == "repair") != (not feas0[p])]   # q_0 = 0 on a feasible start would show here
print("boards where start type 'repair' differs from q_0 = 0:", mism)
res = {"ctx0_equal_to_" + first: res_ctx, "start_type": stype, "start_type_vs_q0_mismatch": mism, "groups": G, "lines": {}, "pairs": {}, "per_board": {}, "heldout": {}}
for nm, E in L.items():
    res["lines"][nm] = {g: summ(E, ps) for g, ps in G.items() if ps}
    res["per_board"][nm] = {p: {k: mean([E[(p, s)][k] for s in SEEDS]) if all(E[(p, s)][k] is not None for s in SEEDS) else None
                                for k in ("S", "S_fin", "q40", "q40_fin")} | {"ffc": [E[(p, s)]["ffc"] for s in SEEDS], "n": BD[p]["n"]}
                            for p in pids}
for pr in a.pair:
    A, B = pr.split(":")
    res["pairs"][pr] = {g: pair(L[A], L[B], ps) for g, ps in G.items() if ps}
HG = {"n7": sorted(p for p in HP if HP[p]["group_id"].endswith("/n7")), "n5": sorted(p for p in HP if HP[p]["group_id"].endswith("/n5"))}
for nm, E in H.items():
    res["heldout"][nm] = {g: summ(E, ps) for g, ps in HG.items()} | {"per_board": {
        p: {k: mean([E[(p, s)][k] for s in SEEDS]) if all(E[(p, s)][k] is not None for s in SEEDS) else None
            for k in ("S", "S_fin", "q40", "q40_fin")} for ps in HG.values() for p in ps}}
json.dump(res, open(a.out + ".json", "w"), indent=1)
f = lambda x, k="mean": "-" if x is None else ("%.3f (%s; %.3f)" % (x[k], "-" if x["se_boards"] is None else "%.3f" % x["se_boards"], x["se_seeds"]))
out = ["# Job 4 reading: %s" % ", ".join(L), "", "first-decision context md5 equal to %s's (of %d episodes): %s" % (first, len(ctx[first]), res_ctx), "",
       "start type per board (repair / full-spreader / other feasible): %s; boards where 'repair' differs from q_0 = 0: %s" % (
           {t: sum(1 for p in pids if stype[p] == t) for t in ("repair", "full-spreader", "other feasible")}, mism or "none"), "", "## Lines (mean (se boards; se seeds))", "",
       "| line | group | boards | S_40 | finished S_40 | q_40 | finished q_40 | ever feasible | ffc median |", "|---|---|---|---|---|---|---|---|---|"]
for nm, gs in res["lines"].items():
    for g, s in gs.items():
        out.append("| %s | %s | %d | %s | %s | %s | %s | %.3f | %s |" % (nm, g, s["boards"], f(s["S"]), f(s["S_fin"]), f(s["q40"]), f(s["q40_fin"]),
                                                                         s["ever_feasible"], s["ffc_median"]))
for pr, gs in res["pairs"].items():
    out += ["", "## Pair %s (d (se boards; se seeds), W/L boards on S_40)" % pr.replace(":", " - "), "",
            "| group | dS_40 | (a) | (b) | d finished S_40 | dq_40 | d finished q_40 | W/L |", "|---|---|---|---|---|---|---|---|"]
    for g, s in gs.items():
        out.append("| %s | %s | %s | %s | %s | %s | %s | %d/%d |" % (g, f(s["S"], "d"), f(s["a"], "d"), f(s["b"], "d"), f(s["S_fin"], "d"),
                                                                    f(s["q40"], "d"), f(s["q40_fin"], "d"), s["S"]["W"], s["S"]["L"]))
if H:
    out += ["", "## Training boards beside held-out boards (S_40 / q_40 / finished q_40)", "",
            "| line | n | training boards | held-out boards |", "|---|---|---|---|"]
    g3 = lambda s: "%s / %s / %s" % tuple("-" if s[k] is None else "%.3f" % s[k]["mean"] for k in ("S", "q40", "q40_fin"))
    for nm in H:
        if nm in res["lines"]:
            for g in ("n7", "n5"):
                out.append("| %s | %s | %s (%d) | %s (%d) |" % (nm, g, g3(res["lines"][nm][g]), res["lines"][nm][g]["boards"],
                                                               g3(res["heldout"][nm][g]), res["heldout"][nm][g]["boards"]))
out += ["", "## Per board (S_40 mean over seeds; ffc per seed)", "", "| board | n | start type | " + " | ".join(L) + " |",
        "|---|---|---|" + "---|" * len(L)]
for p in pids:
    out.append("| %s | %d | %s | %s |" % (p[-4:], BD[p]["n"], stype[p], " | ".join("%.3f %s" % (res["per_board"][nm][p]["S"], res["per_board"][nm][p]["ffc"]) for nm in L)))
open(a.out + ".md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
