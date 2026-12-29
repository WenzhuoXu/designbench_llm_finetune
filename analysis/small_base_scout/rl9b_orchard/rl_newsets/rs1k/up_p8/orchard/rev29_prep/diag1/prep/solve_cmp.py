import json, sys
from collections import Counter
a, b = ([json.loads(l) for l in open(p)] for p in sys.argv[1:3])
assert [x["id"] for x in a] == [x["id"] for x in b]
n = Counter(); bad = []
for x, y in zip(a, b):
    c = x["id"].split("/")[0]
    same = {k: x[k] == y[k] for k in ("text", "obj", "feas", "cons", "failure", "nat")}
    n[c, "designs"] += 1; n[c, "no ts"] += x["ts"] is None; n[c, "all equal"] += all(same.values())
    n[c, "late here"] += y["late"] is not None; n[c, "late in t1w run"] += x["late"] is not None
    if y["late_t1ope"] is not None or y["late"] is not None:
        if y["id"].split("/")[1] != "d0":
            n[c, "late compared"] += 1; n[c, "late equal"] += y["late"] == y["late_t1ope"]
    if not all(same.values()):
        bad.append((x["id"], [k for k, v in same.items() if not v]))
for c in sorted({k[0] for k in n}):
    print(c, {k[1]: v for k, v in n.items() if k[0] == c})
print("designs", len(a), "all equal", len(a) - len(bad), "not equal", bad[:10])
print("late_err in any text:", sum("late_err" in y["text"] for y in b))
