import json
import re
import sys

A, B = (json.load(open(p)) for p in sys.argv[1:3])
NOTE = re.compile(r" \(offset (\S+) mV\)")
HEAD = re.compile(r"^CALL \d+: design #(\d+) = .*? \| feasible .*\| ", re.M)
bad = 0
assert set(A) == set(B)
for p in sorted(A):
    a, b = A[p], B[p]
    n = lines = neg = other = wrong = 0
    for x, y in zip(a["prompts"], b["prompts"]):
        assert len(x) == len(y)
        n += 1
        for (_, s), (_, t) in zip(x, y):
            other += NOTE.sub("", t) != s
            for ln in t.split("\n"):
                m = NOTE.search(ln)
                if m:
                    lines += 1
                    neg += m.group(1).startswith("-")
                    v = b["vos"][int(HEAD.match(ln).group(1))]
                    wrong += "%.4g" % v != "%.4g" % float(m.group(1))
                    wrong += abs(abs(float(m.group(1))) - float(re.search(r"vos_abs (\S+)", ln).group(1))) > 1e-3 * abs(v)
    ok = len(a["prompts"]) == len(b["prompts"]) and not other and not wrong and lines
    bad += not ok
    print("%s | %s | prompts %d | summary lines with the offset %d (negative %d) | other differences %d | wrong values %d | replayed kinds that differ %d, %d | %s" % (
        a["pid"], p.split("/")[-2], n, lines, neg, other, wrong, a["kinds_off"], b["kinds_off"], "ok" if ok else "FAIL"))
print("ALL OK" if not bad else "FAILED %d" % bad)
sys.exit(1 if bad else 0)
