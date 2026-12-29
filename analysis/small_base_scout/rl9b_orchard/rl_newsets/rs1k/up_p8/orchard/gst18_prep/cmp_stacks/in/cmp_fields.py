"""cmp_fields.py: which stored result fields differ between lab27/t1ope/stack (stored bank) and lab27/t1opw/stack (solved here), over 24 designs."""
import collections
import json
import os

from cmp_stacks import P, ROOT, strip
from dopt.families import load_env


def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, p + "/" + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, p + "[]")
            if i > 400:
                break
    else:
        yield p, x


rows = [json.loads(l) for f in ("bases", "starts") for l in open(ROOT + "/gst18_prep/b/bank/%s.jsonl" % f)]
c, ex = collections.Counter(), {}
for v in rows[::len(rows) // 24][:24]:
    a, b = strip(v["result"]), strip(json.loads(json.dumps(load_env(P[v["c"]]).solve({"params": v["params"]}).to_json())))
    A, B = list(flat(a)), list(flat(b))
    ka, kb = {k for k, _ in A}, {k for k, _ in B}
    for k in ka ^ kb:
        c["only in " + ("stored" if k in ka else "this") + " " + k] += 1
    for (k, x), (_, y) in zip(A, B) if len(A) == len(B) else ():
        if x != y and not (x != x and y != y):
            c[k] += 1
            ex.setdefault(k, (x, y))
    c["designs"] += 1
print(dict(c))
print(ex)
