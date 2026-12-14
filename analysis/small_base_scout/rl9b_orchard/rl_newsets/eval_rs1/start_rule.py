"""rs1 start-model rule (coordinator 12-13): start = the lab27 step-6 adapter if and only if, in stage 86's T1pub paired
table against cs3, the 'mean over seeds' row for all problems has a before-both-feasible difference (a) that is positive
and larger than both of its standard errors (over problems; over seeds); otherwise cs3.

  python3 start_rule.py pair3_lab27s6_vs_cs3_T1pub.json pair3_lab27s6_vs_cs3_T1pub.md

Line 1: step6 | cs3. Then the numbers read from the JSON (the table's own values, unrounded) and the table's row."""
import json
import math
import sys

res = json.load(open(sys.argv[1], encoding="utf-8"))
arms = list(res["pairs"])
assert len(arms) == 1, arms
cell = res["pairs"][arms[0]]["cells"]["all"]
a = cell["a"]
m, sp, ss = (a.get(k) for k in ("mean", "se_problems", "se_seeds"))
ok = all(isinstance(x, (int, float)) and math.isfinite(x) for x in (m, sp, ss)) and m > 0 and m > sp and m > ss
print("step6" if ok else "cs3")
print(f"arm {arms[0]}, ref {res['ref']}, cell all (n {cell['n']}), paired {len(res['paired'])}, missing {res['missing'] or 'none'}: "
      f"(a) mean {m!r}, se_problems {sp!r}, se_seeds {ss!r}; d mean {cell['d']['mean']!r}; b mean {cell['b']['mean']!r}")
for line in open(sys.argv[2], encoding="utf-8"):
    if line.startswith("| all (") and "mean over seeds" in line:
        print("row: " + line.strip())
