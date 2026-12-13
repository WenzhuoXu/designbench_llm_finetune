"""T1pub collection score inputs and yield (coordinator 12-13).
  prep:  python t1c_yield.py prep STATES TRAIN_0942 N OUT   -> the first N states of the draw order (0 = all) with
         s_P = 2|better - ordinary| from the 09:42 train file (improve reward 0.5 x gain / |better - ordinary| in
         lab27_reward's linear cell, C_O = 1); the pool stores s_P None (its header file has no `ordinary`).
  yield: python t1c_yield.py yield STATES_SCORE STATES_SCORED -> both-rule states (both 27B continuations strictly above
         every step-4 sibling: the stored continuation and three fresh, lab27_score.py's win test) per circuit and phase,
         against the no-difference expectation 1/15 per scored state (2 of 6 exchangeable samples on top)."""
import collections
import json
import sys


def witnesses(r):
    w = r.get("witnesses_private") or {}
    if isinstance(w, list):
        return {x.get("name"): x for x in w}
    return w


if sys.argv[1] == "prep":
    st, pf, n, out = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    sp = {}
    for line in open(pf, encoding="utf-8"):
        r = json.loads(line)
        w = witnesses(r)
        sp[r["problem_id"]] = 2.0 * abs(float(w["better"]["objective"]) - float(w["ordinary"]["objective"]))
    rows = sorted((json.loads(l) for l in open(st, encoding="utf-8") if l.strip()), key=lambda e: int(e["order"]))
    rows = rows[:n] if n else rows
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for e in rows:
            e["s_P"] = sp[e["problem_id"]]
            e["s_P_rule"] = "2|better - ordinary|, T1pub train 09:42 (09e6aa46)"
            f.write(json.dumps(e, sort_keys=True) + "\n")
    print(len(rows), "states; s_P", {k.replace("T1pub_", ""): round(v, 1) for k, v in sorted(sp.items())})
    sys.exit(0)

st, sc = sys.argv[2], sys.argv[3]
S = {}
for line in open(st, encoding="utf-8"):
    if line.strip():
        e = json.loads(line)
        S[e["sid"]] = e
n, both, either = collections.Counter(), collections.Counter(), collections.Counter()
for line in open(sc, encoding="utf-8"):
    r = json.loads(line)
    e = S[r["sid"]]
    key = (e["problem_id"].replace("T1pub_", ""), e["phase"])
    bu = max(r["U_cs3"])
    nw = sum(1 for x in r["U_g27"] if x > bu + 1e-12)
    n[key] += 1
    both[key] += nw == 2
    either[key] += nw >= 1
listed = collections.Counter((e["problem_id"].replace("T1pub_", ""), e["phase"]) for e in S.values())
print("| circuit | phase | states | scored | both rule | expectation (1/15) | either sample |")
print("|---|---|---|---|---|---|---|")
for key in sorted(listed):
    print("| %s | %s | %d | %d | %d | %.2f | %d |" % (key[0], key[1], listed[key], n[key], both[key], n[key] / 15.0, either[key]))
for ph in ("repair", "improve"):
    ks = [k for k in listed if k[1] == ph]
    print("| all | %s | %d | %d | %d | %.2f | %d |" % (ph, sum(listed[k] for k in ks), sum(n[k] for k in ks),
                                                   sum(both[k] for k in ks), sum(n[k] for k in ks) / 15.0,
                                                   sum(either[k] for k in ks)))
print("| all | both | %d | %d | %d | %.2f | %d |" % (len(S), sum(n.values()), sum(both.values()), sum(n.values()) / 15.0,
                                                 sum(either.values())))
