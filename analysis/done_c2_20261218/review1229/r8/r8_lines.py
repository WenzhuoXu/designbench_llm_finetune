"""Round 8: line values of criterion-2 tables (score_c2.py output, or a join of them): mean raw / finished q_40,
SE over problems (sd of per-problem means / sqrt(n)) and SE over seeds (sd of per-seed means / sqrt(n)), as paired_c2.py.
usage: r8_lines.py NAME=TABLE.json ...  -> markdown rows on stdout"""
import json, statistics, sys
from collections import defaultdict


def se(xs):
    return statistics.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan")


print("| line | table | episodes | problems | seeds | q40 raw (se problems / se seeds) | finished q40 (se problems / se seeds) |")
print("|---|---|---|---|---|---|---|")
for spec in sys.argv[1:]:
    nm, path = spec.split("=", 1)
    E = json.load(open(path))["episodes"]
    row = []
    for q in ("q40_raw", "q40_fin"):
        byp, bys = defaultdict(list), defaultdict(list)
        for e in E:
            byp[e["problem_id"]].append(e[q]); bys[int(e["seed"])].append(e[q])
        row.append("%.3f (%.3f / %.3f)" % (statistics.mean(e[q] for e in E), se([statistics.mean(v) for v in byp.values()]),
                                           se([statistics.mean(v) for v in bys.values()])))
    seeds = sorted({int(e["seed"]) for e in E})
    print("| %s | %s | %d | %d | %d-%d | %s | %s |" % (nm, path, len(E), len({e["problem_id"] for e in E}), seeds[0], seeds[-1], *row))
