"""Review 12-29, Task 10.18 (interim): Job 4's 24 T4 training boards beside the 10 held-out boards.

Per board: n, ordinary and better reference levels, better source, whether the board is in cs3's training rows and in
pool_pkb1, and per line raw S_40 and finished q_40 (mean over the seeds present; k of 3 stated where fewer).
S_40 and q_40 from readout_d.episode (as read_job4.py); finished q_40 from the score_c2.py output (T4 finisher hw on the
design held at call 40).
Totals per line: board means averaged over boards; se over boards = sd(board means)/sqrt(boards); se over seeds = sd of
the three per-seed means / sqrt(3), given only where every board has all three seeds.  Also the lines on the cells
(board, seed) base 27B has finished, the training - held-out gap (se = root sum of the two squared board ses), and the
gap of line - base 27B (per-board paired differences).

usage: PYTHONPATH=code/pair3k:code:HARNESS python t1018.py --train P.jsonl --boards boards.json --heldout-problems H.jsonl
       --members members.json --line NAME=EPDIR=SCORE.json ... --ho NAME=EPDIR=SCORE.json ... --partial NAME --out PREFIX
"""
import argparse, glob, json, math, os, statistics
import readout_d as R

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True); ap.add_argument("--boards", required=True)
ap.add_argument("--heldout-problems", required=True); ap.add_argument("--members", required=True)
ap.add_argument("--line", action="append", required=True); ap.add_argument("--ho", action="append", required=True)
ap.add_argument("--partial", action="append", default=[]); ap.add_argument("--out", required=True)
a = ap.parse_args()
SEEDS = (0, 1, 2)
rd = lambda p: {json.loads(l)["problem_id"]: json.loads(l) for l in open(p) if l.strip()}
TP, HP = rd(a.train), rd(a.heldout_problems)
BD = json.load(open(a.boards))["boards"]
MB = json.load(open(a.members))
mean = lambda xs: sum(xs) / len(xs)
se = lambda xs: statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else None
wit = lambda w: float(w["objective"]) if isinstance(w, dict) else float(w)
nof = lambda p, pr: BD[p]["n"] if p in BD else int(pr["group_id"].rsplit("/n", 1)[1])


def load(spec, probs, partial):
    nm, edir, sc = spec.split("=")
    fin = {(r["problem_id"], int(r["seed"])): r["q40_fin"] for r in json.load(open(sc))["episodes"]}
    E = {}
    for p in probs:
        for s in SEEDS:
            f = os.path.join(edir, "%s__s%d.jsonl" % (p, s))
            if not os.path.exists(f):
                assert partial, (nm, p, s, "missing")
                continue
            last = json.loads(open(f).read().rstrip("\n").rsplit("\n", 1)[-1])
            assert last.get("type") == "footer" and not last.get("failed"), f
            e = R.episode(f, probs[p])
            qf = fin.get((p, s))
            assert qf is not None, (nm, p, s, "no finished row")
            E[(p, s)] = {"S": e["S_B"], "q40": e["q"][e["B"]], "qf": qf}
    return nm, E


TR = dict(load(s, TP, s.split("=")[0] in a.partial) for s in a.line)
HO = dict(load(s, HP, False) for s in a.ho)
KEYS = ("S", "q40", "qf")


def bmeans(E, pids, k, cells=None):
    out = {}
    for p in pids:
        v = [E[(p, s)][k] for s in SEEDS if (p, s) in E and (cells is None or (p, s) in cells)]
        if v:
            out[p] = mean(v)
    return out


def tot(E, pids, cells=None):
    r = {"cells": sum(1 for p in pids for s in SEEDS if (p, s) in E and (cells is None or (p, s) in cells))}
    full = all((p, s) in E for p in pids for s in SEEDS) and cells is None
    for k in KEYS:
        bm = bmeans(E, pids, k, cells)
        r["boards"] = len(bm)
        r[k] = {"mean": mean(list(bm.values())) if bm else None, "se_boards": se(list(bm.values())),
                "se_seeds": se([mean([E[(p, s)][k] for p in pids]) for s in SEEDS]) if full else None, "bm": bm}
    return r


def gap(x, y):
    r = {}
    for k in KEYS:
        if x[k]["mean"] is None or x[k]["se_boards"] is None:
            r[k] = None; continue
        r[k] = {"d": x[k]["mean"] - y[k]["mean"], "se": math.hypot(x[k]["se_boards"], y[k]["se_boards"])}
    return r


def dgap(A, B, cells, tp, hp):
    """gap of (A - B): per-board paired differences on B's cells, training minus held-out"""
    r = {}
    for k in KEYS:
        t = [mean([A[(p, s)][k] - B[(p, s)][k] for s in SEEDS if (p, s) in cells]) for p in tp if any((p, s) in cells for s in SEEDS)]
        h = [mean([HA[(p, s)][k] - HB[(p, s)][k] for s in SEEDS]) for p in hp]
        r[k] = {"train": mean(t), "se_train": se(t), "heldout": mean(h), "se_heldout": se(h), "d": mean(t) - mean(h),
                "se": math.hypot(se(t), se(h)) if len(t) > 1 else None, "boards": len(t)}
    return r


tp, hp = sorted(TP), sorted(HP)
part = a.partial[0] if a.partial else None
cells = set(TR[part]) if part else None
res = {"members_md5": MB.get("_note"), "train": {}, "heldout": {}, "same_cells": {}, "gap": {}, "gap_same_cells": {}, "dgap": {}, "rows": {}}
for nm in TR:
    res["train"][nm] = tot(TR[nm], tp)
    res["heldout"][nm] = tot(HO[nm], hp)
    res["gap"][nm] = gap(res["train"][nm], res["heldout"][nm])
    if part:
        res["same_cells"][nm] = tot(TR[nm], tp, cells)
        res["gap_same_cells"][nm] = gap(res["same_cells"][nm], res["heldout"][nm])
for nm in TR:
    if part and nm != part:
        HA, HB = HO[nm], HO[part]
        res["dgap"]["%s - %s" % (nm, part)] = dgap(TR[nm], TR[part], cells, tp, hp)
ns = sorted({nof(p, TP[p]) for p in tp})
res["by_n"] = {}
for nn in ns:
    t = [p for p in tp if nof(p, TP[p]) == nn]; h = [p for p in hp if nof(p, HP[p]) == nn]
    res["by_n"][nn] = {nm: {"train": tot(TR[nm], t), "heldout": tot(HO[nm], h) if h else None} for nm in TR}

L = list(TR)
cell = lambda E, p: "-" if not any((p, s) in E for s in SEEDS) else "%.3f / %.3f%s" % (
    bmeans(E, [p], "S")[p], bmeans(E, [p], "qf")[p],
    "" if all((p, s) in E for s in SEEDS) else " (%d/3)" % sum((p, s) in E for s in SEEDS))
out = ["# Task 10.18 interim tables", "", "cell = raw S_40 / finished q_40, mean over seeds (k/3 where fewer than 3 finished)", ""]
for title, probs, E in (("Training boards (Job 4)", TP, TR), ("Held-out boards", HP, HO)):
    out += ["## " + title, "", "| board | n | ordinary | better | better from | cs3 rows | pool_pkb1 | " + " | ".join(L) + " |",
            "|---|---|---|---|---|---|---|" + "---|" * len(L)]
    for p in sorted(probs):
        w = probs[p]["witnesses_private"]; b = w["better"]
        src = ("job4 label" if isinstance(b, dict) and str(b.get("source", "")).startswith("job4") else
               "record")
        out.append("| %s | %d | %.4g | %.4g | %s | %s | %s | %s |" % (
            p[-4:], nof(p, probs[p]), wit(w["ordinary"]), wit(b), src, "yes" if p in MB["cs3_rows"] else "no",
            "yes" if p in MB["pool_pkb1"] else "no", " | ".join(cell(E[nm], p) for nm in L)))
    out.append("")
f = lambda x: "-" if x is None or x["mean"] is None else "%.3f (%s; %s)" % (
    x["mean"], "-" if x["se_boards"] is None else "%.3f" % x["se_boards"], "-" if x["se_seeds"] is None else "%.3f" % x["se_seeds"])
g = lambda x, d="d", s="se": "-" if x is None else "%+.3f (%s)" % (x[d], "-" if x[s] is None else "%.3f" % x[s])
out += ["## Totals (mean (se boards; se seeds))", "", "| line | side | boards | episodes | S_40 | q_40 | finished q_40 |", "|---|---|---|---|---|---|---|"]
for nm in L:
    sides = [("training", res["train"][nm])]
    if part and nm != part:
        sides.append(("training, on %s's finished cells" % part, res["same_cells"][nm]))
    sides.append(("held-out", res["heldout"][nm]))
    for sd_, r in sides:
        out.append("| %s | %s | %d | %d | %s |" % (nm, sd_, r["boards"], r["cells"], " | ".join(f(r[k]) for k in KEYS)))
out += ["", "## Training - held-out (se over boards, both sides)", "", "| line | training side | S_40 | q_40 | finished q_40 |", "|---|---|---|---|---|"]
for nm in L:
    out.append("| %s | all its boards | %s |" % (nm, " | ".join(g(res["gap"][nm][k]) for k in KEYS)))
    if part and nm != part:
        out.append("| %s | %s's finished cells | %s |" % (nm, part, " | ".join(g(res["gap_same_cells"][nm][k]) for k in KEYS)))
if res["dgap"]:
    out += ["", "## Line - %s, per-board paired: training, held-out, and the difference of the two" % part, "",
            "| pair | boards | quantity | training | held-out | training - held-out |", "|---|---|---|---|---|---|"]
    for pr, r in res["dgap"].items():
        for k in KEYS:
            x = r[k]
            out.append("| %s | %d + %d | %s | %s | %s | %s |" % (pr, x["boards"], len(hp), {"S": "S_40", "q40": "q_40", "qf": "finished q_40"}[k],
                                                               g(x, "train", "se_train"), g(x, "heldout", "se_heldout"), g(x)))
out += ["", "## By n (finished q_40; boards, episodes)", "", "| n | " + " | ".join("%s training | %s held-out" % (nm, nm) for nm in L) + " |",
        "|---|" + "---|---|" * len(L)]
h = lambda r: "-" if r is None or r["qf"]["mean"] is None else "%.3f (%d, %d)" % (r["qf"]["mean"], r["boards"], r["cells"])
for nn in ns:
    out.append("| %d | %s |" % (nn, " | ".join("%s | %s" % (h(res["by_n"][nn][nm]["train"]), h(res["by_n"][nn][nm]["heldout"])) for nm in L)))
json.dump(res, open(a.out + ".json", "w"), indent=1)
open(a.out + ".md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
