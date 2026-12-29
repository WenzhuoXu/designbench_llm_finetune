"""Per-circuit d, (a), (b) with the se over seeds, from section 2 of pair3_*.md; and, for each circuit, (a) split by whether both, one or no line crossed,
with the crossing calls. argv: TABLE.md [...]"""
import re, statistics as st, sys
from collections import defaultdict
se = lambda v: st.stdev(v) / len(v) ** .5
for f in sys.argv[1:]:
    R = defaultdict(list)
    for l in open(f):
        m = re.match(r"\| (T1pub_\S+) \| (\d+) \| (\S+) \| (\S+) \| (\S+) \| (\S+) \| (\S+) \| (\S+) \| (\S+) / (\S+) \|", l)
        if m: g = m.groups(); R[g[0]].append([float(x) for x in g[2:7]] + [None if x == "None" else int(x) for x in g[8:10]])
    print("##", f.split("/")[-1])
    T = []
    for p, v in R.items():
        d, a, b = ([x[i] for x in v] for i in (2, 3, 4))
        both = [x for x in v if x[5] is not None and x[6] is not None]; one = [x for x in v if (x[5] is None) != (x[6] is None)]
        print("%-16s n %d d %+.3f (%.3f) a %+.3f (%.3f) b %+.3f (%.3f) | a from seeds both crossed %+.3f (n %d, median calls arm / ref %s / %s, arm earlier %d later %d), one crossed %+.3f (n %d)" % (
            p, len(v), st.mean(d), se(d), st.mean(a), se(a), st.mean(b), se(b), sum(x[3] for x in both) / len(v), len(both), st.median([x[5] for x in both]) if both else None,
            st.median([x[6] for x in both]) if both else None, sum(x[5] < x[6] for x in both), sum(x[5] > x[6] for x in both), sum(x[3] for x in one) / len(v), len(one)))
        T.append((st.mean(d), st.mean(a), st.mean(b), sum(x[3] for x in both) / len(v), sum(x[3] for x in one) / len(v)))
    print("mean of circuits: d %+.4f a %+.4f b %+.4f | a both crossed %+.4f, one crossed %+.4f" % tuple(st.mean(x) for x in zip(*T)))
