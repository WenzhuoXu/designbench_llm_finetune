"""Task 4.2: per-line and per-board means over seeds from task42.json (formatting only).
usage: agg42.py task42.json [NAME=b1,b2,...]...   extra aggregate rows over the named board subsets (round 8).
Round 9 copy: header "ffc (per seed)", any seed count."""
import collections, json, statistics, sys
R = json.load(open(sys.argv[1]))
m = lambda xs: statistics.mean(xs) if xs else float("nan")
K = ["raised incumbent", "evaluated, no gain", "infeasible", "refused", "malformed", "revisit (uncharged)"]
out = []
hdr = ("| line | board | ffc (per seed) | spr n @ffc | spr cost @ffc | total @ffc | spr n @40 | spr cost @40 | total @40 | "
       "q@ffc | q40 raw | q40 fin | raised | no gain | infeas | refused | malformed | revisit |")
out += [hdr, "|" + "---|" * 18]
for ln, rows in R.items():
    groups = collections.OrderedDict()
    for r in rows:
        groups.setdefault(r["board"], []).append(r)
    for spec in sys.argv[2:]:
        nm, bs = spec.split("=")
        groups[nm] = [r for r in rows if r["board"] in bs.split(",")]
    groups["all %d" % len({r["board"] for r in rows})] = rows
    for b, rs in groups.items():
        f = [r for r in rs if r["ffc"] is not None]
        g = lambda key, sub: m([r[key][sub] for r in f])
        fin = [r["q_B_fin"] for r in rs if isinstance(r["q_B_fin"], float)]
        ffc = ",".join(str(r["ffc"]) for r in rs) if b in {r["board"] for r in rows} else "median %s" % statistics.median([r["ffc"] for r in f])
        out.append("| %s | %s | %s | %.2f | %.3f | %.3f | %.2f | %.3f | %.3f | %.3f | %.3f | %s | %s |" % (
            ln, b, ffc, g("at_ffc", "n_spreader"), g("at_ffc", "spreader_cost"), g("at_ffc", "cost"),
            g("at_B", "n_spreader"), g("at_B", "spreader_cost"), g("at_B", "cost"), m([r["q_ffc"] for r in f]),
            m([r["q_B_raw"] for r in rs]), "%.3f" % m(fin) if fin else "not stored",
            " | ".join("%.2f" % m([r["post"].get(k, 0) for r in rs]) for k in K)))
out += ["", "| line | calls | spacing | keep-out | edge | rail | other (by kind) |", "|---|---|---|---|---|---|---|"]
for ln, rows in R.items():
    for lab, key in (("1-40", "refused_all"), ("after first feasible", "refused_post")):
        c = collections.Counter()
        for r in rows:
            c.update(r[key])
        oth = {k[7:]: v for k, v in c.items() if k.startswith("other: ")}
        out.append("| %s | %s | %d | %d | %d | %d | %d (%s) |" % (ln, lab, c["spacing"], c["keep-out"], c["edge"], c["rail"],
                   sum(oth.values()), "; ".join("%s %d" % kv for kv in sorted(oth.items())) or "-"))
print("\n".join(out))
