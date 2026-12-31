"""Review 12-29, Task 9.5 side facts: where base 27B's first-decision context differs from fcr1g17's, footer wall time and
tokens per line, and the frozen labels of the provisional boards beside the state after cs3.  Standard library only.
usage: python3 -I t95_side.py JOB4_DIR
"""
import collections, glob, json, os, re, statistics, sys

J = sys.argv[1]
L = {"fcr1g17": "meas_fcr1g17/runs/episodes_T4/fcr1_qwen35_9b_g17", "mpr1": "meas_mpr1/runs/episodes_T4/mpr1_qwen35_9b_s72",
     "cs3": "meas_cs3/runs/episodes_T4/cs3_qwen35_9b", "base27b": "meas_base27b/runs/episodes_T4/base_qwen38"}


def recs(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def walk(a, b, path=""):
    if type(a) is not type(b):
        yield path, a, b
    elif isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            yield from walk(a.get(k), b.get(k), path + "/" + str(k))
    elif isinstance(a, list):
        if len(a) != len(b):
            yield path + "[len]", len(a), len(b)
        for i, (x, y) in enumerate(zip(a, b)):
            yield from walk(x, y, path + "[%d]" % i)
    elif a != b:
        yield path, a, b


first, foot = {}, {}
for ln, d in L.items():
    for p in sorted(glob.glob(os.path.join(J, d, "*.jsonl"))):
        r = recs(p); k = os.path.basename(p)[:-6]
        first[(ln, k)] = next(x for x in r if x.get("type") == "decision")["context"]
        foot[(ln, k)] = (r[-1], sum(x.get("type") == "decision" for x in r), int(r[0]["problem"]["group_id"].rsplit("/n", 1)[1]))
for ln in ("mpr1", "cs3", "base27b"):
    c, ex = collections.Counter(), {}
    for (l, k), x in first.items():
        if l == ln:
            for path, a, b in walk(first[("fcr1g17", k)], x):
                q = re.sub(r"\[\d+\]", "[]", path); c[q] += 1; ex.setdefault(q, (k, str(a)[:300], str(b)[:300]))
    print("context diff", ln, dict(c))
    for q, e in ex.items():
        print("   ", q, e)
print("footer keys", sorted(foot[("base27b", "T4_board_0000__s0")][0]))
for ln in L:
    v = [x for (l, _), x in foot.items() if l == ln]
    print(ln, len(v), "decisions mean %.1f" % statistics.mean(x[1] for x in v),
          {k: round(statistics.mean(x[0][k] for x in v), 1) for k in v[0][0] if isinstance(v[0][0][k], (int, float)) and not isinstance(v[0][0][k], bool) and all(isinstance(x[0].get(k), (int, float)) for x in v)},
          "by n decisions/wall_s", {n: (round(statistics.mean(x[1] for x in v if x[2] == n), 1), round(statistics.mean(x[0]["wall_s"] for x in v if x[2] == n))) for n in (4, 5, 6, 7) if "wall_s" in v[0][0]})
A, B = (json.load(open(os.path.join(J, "tables", "labels_table_after_%s.json" % t))) for t in ("cs3", "base27b"))
print("labels keys", str(A)[:300])
for path, a, b in walk(A, B):
    print("label", path, a, "->", b)
