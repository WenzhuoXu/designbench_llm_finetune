"""Why TREES lose lines (CPU; 11-28): on truth-applied unflagged held-out-problem questions, per family, the share
TREES predicts applied, and direction accuracy on headline moving lines split by whether TREES predicted applied; the
share of lines TREES writes 'same' on true up/down lines.
    python trees_regime_check.py QUERIES QFLAGS LFLAGS KEY TREES.jsonl [TREES2.jsonl ...]
"""
import collections
import json
import sys

sys.path.insert(0, "/storage/wxu/con1/full_eval")
import dir_split as DS  # noqa: E402

qp, fp, lp, key = sys.argv[1:5]
qs = {json.loads(l)["sid"]: json.loads(l) for l in open(qp)}
qf = {(l.split("\t")[0], int(l.split("\t")[1])) for l in open(fp) if l.strip()}
lf = {(l.split("\t")[0], int(l.split("\t")[1]), l.split("\t")[2]) for l in open(lp) if l.strip()}
T = {}
for p in sys.argv[5:]:
    for l in open(p):
        r = json.loads(l)
        T[(r["sid"], r["qi"])] = r["facets"]
c = collections.defaultdict(collections.Counter)
for k, f in T.items():
    q = qs[k[0]]
    m = q["moves"][k[1]]
    if k in qf or m["verdict"] == "refused":
        continue
    fam = q["variant"]
    app = str(f.get("regime", "")).startswith("applied")
    c[fam]["questions"] += 1
    c[fam]["TREES says applied"] += app
    for met, b0 in q["metrics0"].items():
        av = m["metrics_after"].get(met)
        if not (isinstance(av, (int, float)) and isinstance(b0, (int, float))) or met in DS.F.DIRECT.get(fam, set()) \
                or (k[0], k[1], met) in lf:
            continue
        td = DS.tdir(float(b0), float(av))
        if td == "same":
            continue
        c[fam]["lines"] += 1
        if app:
            w = (f.get(key) or {}).get(met)
            c[fam]["lines, TREES applied"] += 1
            c[fam]["right, TREES applied"] += w == td
            c[fam]["'same' written"] += w == "same"
print("# trees_regime_check key %s" % key)
tot = collections.Counter()
for fam in sorted(c):
    x = c[fam]
    tot.update(x)
for fam in sorted(c) + ["ALL"]:
    x = tot if fam == "ALL" else c[fam]
    print("  %-10s questions %4d: TREES says applied %.3f | lines %5d: lines with TREES applied %.3f, accuracy there %.3f, "
          "'same' written on true up/down %.3f" % (
              fam, x["questions"], x["TREES says applied"] / max(1, x["questions"]), x["lines"],
              x["lines, TREES applied"] / max(1, x["lines"]), x["right, TREES applied"] / max(1, x["lines, TREES applied"]),
              x["'same' written"] / max(1, x["lines, TREES applied"])))
