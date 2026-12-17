import json, sys
o = json.load(open(sys.argv[1]))


def f(x, d=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        s = f"{x:.{d}f}"
        return "0" if float(s) == 0 else s
    return str(x)


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


for cell, name in (("T1pub|improve", "T1pub after feasibility (lsv1)"), ("T1pub|repair", "T1pub repair (rs1k, reference)")):
    t = o["tables"][cell]
    print(f"\n#### {name}: reward per row\n")
    hdr = "| update | rows | nonzero r | mean r | q25 | median | q75 | invalid rows |" + (" V(after) > V(before) |" if cell.endswith("improve") else "")
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for r in t:
        q = r["q"]
        line = f"| {r['u']} | {r['rows']} | {pct(r['nonzero'])} | {f(r['mean'], 4)} | {f(q[0], 4)} | {f(q[1], 4)} | {f(q[2], 4)} | {pct(r['invalid'])} |"
        if cell.endswith("improve"):
            line += f" {pct(r['V_up'])} |"
        print(line)
    print(f"\n#### {name}: edits\n")
    print("| update | rows r > 0 | changed an M | changed >= 2 params | median rel. change of largest edit | all rows | changed an M | changed >= 2 params | median rel. change of largest edit | no executed edit (all rows) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in t:
        p, a = r["pos"], r["all"]
        print(f"| {r['u']} | {p['n']} | {pct(p.get('M'))} | {pct(p.get('multi'))} | {f(p.get('med_rel_largest'))} | {a['n']} | {pct(a.get('M'))} | {pct(a.get('multi'))} | {f(a.get('med_rel_largest'))} | {pct(a.get('no_edit'))} |")
    print(f"\n#### {name}: prefix groups\n")
    print("| update | groups | with 4 sessions | 4 identical session returns | share |")
    print("|---|---|---|---|---|")
    for r in t:
        print(f"| {r['u']} | {r['groups_all']} | {r['groups4']} | {r['groups_identical']} | {pct(r['groups_identical'] / r['groups4'] if r['groups4'] else None)} |")
t = o["tables"]["T1pub|improve"]
print("\n#### T1pub after feasibility: local searches read by the update's rows\n")
print("| update | distinct searches | run during the update | in the run cache from an earlier update | pool build seed | precompute | after the update's rollout |")
print("|---|---|---|---|---|---|---|")
for r in t:
    s = r["searches"]
    hits = s.get("run_cache_before", 0) + s.get("seed:lsearch_seed", 0) + s.get("seed:lsearch_cache", 0)
    print(f"| {r['u']} | {s['distinct']} | {s.get('run_this_update', 0)} | {s.get('run_cache_before', 0)} | {s.get('seed:lsearch_seed', 0)} | {s.get('seed:lsearch_cache', 0)} | {s.get('run_after_rollout', 0)} |")
print("\nsessions by start source:", o["sessions_by_source"], "| rows without a cached search:", o["missing_rows"] or 0)
