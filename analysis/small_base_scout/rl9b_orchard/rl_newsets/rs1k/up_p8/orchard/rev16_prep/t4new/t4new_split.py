"""t4new_split.py ALL DRC_OUT ORCH_OUT N7 NX: the board records cut into two disjoint lists by position in index order per component
count: drc = the first N7 boards of count 7 and the first NX of counts 4, 5, 6 (NX > N7: spares for boards that leave by (d));
Orchard = all later boards."""
import json
import re
import sys

al, a, b, n7, nx = sys.argv[1:6]
R = [json.loads(l) for l in open(al)]
R.sort(key=lambda r: int(r["problem_id"].split("_")[-1]))
pos, out = {}, {a: [], b: []}
for r in R:
    n = int(re.search(r"/n(\d)$", r["group_id"]).group(1))
    pos[n] = pos.get(n, 0) + 1
    out[a if pos[n] <= int(n7 if n == 7 else nx) else b].append(r)
for p, v in out.items():
    with open(p + ".tmp", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in v))
    import os
    os.replace(p + ".tmp", p)
    c = {}
    for r in v:
        c[r["group_id"][-2:]] = c.get(r["group_id"][-2:], 0) + 1
    print(p, len(v), c, "first n7", next(r["problem_id"] for r in v if r["group_id"].endswith("/n7")))
assert not {r["problem_id"] for r in out[a]} & {r["problem_id"] for r in out[b]}
