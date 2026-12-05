"""How thinking ends, per arm (method) and family, from episode logs: every dict carrying 'think_end' (the LLM actor's
reply record) is one decision. Prints closed / budget / im_end fractions, mean and median thinking tokens, and the
share of decisions at the budget.  usage: python think_ends.py <episode dir>...  (dirs searched recursively)"""
import collections, glob, json, statistics, sys

C = collections.defaultdict(collections.Counter)
T = collections.defaultdict(list)


def walk(o, key):
    if isinstance(o, dict):
        if "think_end" in o:
            C[key][o["think_end"]] += 1
            if isinstance(o.get("think_tokens"), int):
                T[key].append(o["think_tokens"])
            return
        for v in o.values():
            walk(v, key)
    elif isinstance(o, list):
        for v in o:
            walk(v, key)


for d in sys.argv[1:]:
    for p in glob.glob(d + "/**/*.jsonl", recursive=True):
        lines = open(p).read().splitlines()
        if not lines:
            continue
        h = json.loads(lines[0])
        key = (h.get("method"), h.get("family"))
        for l in lines[1:]:
            try:
                walk(json.loads(l), key)
            except Exception:
                pass
print("| method | family | decisions | closed | budget | im_end | think tok mean | median |")
print("|---|---|---|---|---|---|---|---|")
for k in sorted(C, key=lambda x: (str(x[0]), str(x[1]))):
    n = sum(C[k].values()); t = T[k]
    f = lambda s: "%.3f" % (C[k][s] / n)
    print("| %s | %s | %d | %s | %s | %s | %s | %s |" % (k[0], k[1], n, f("closed"), f("budget"), f("im_end"),
          "%.0f" % statistics.mean(t) if t else "-", "%.0f" % statistics.median(t) if t else "-"))
