"""Coordinator 12-20 08:35: tables for EXR1_CAUSE.md from exr1_cause_train_b.json (+ the train log's per-step lines).
usage: python3 exr1_cause_summary.py TRAIN.json TRAIN_LOG
"""
import json
import re
import sys
from collections import Counter


def rank(x):
    o = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return round(num / den, 3) if den else None


d = json.load(open(sys.argv[1]))
log = open(sys.argv[2], errors="replace").read().splitlines()
logm = {}
for ln in log:
    m = re.search(r"\bstep:(\d+) ", ln)
    if m and "timing_s/step:" in ln:
        logm[int(m.group(1))] = dict(re.findall(r"((?:dopt/signal_frac|g/abs_a_ret|g/rows|dopt/adv_share)/[^:\s]+):([0-9.eE+-]+)", ln))
for fam in ("T3", "T2pub"):
    print("##", fam)
    print("step | leaves | raw_gain | paid/valued | Gp/valued | Gp/paid | D/valued | rawgain->paid | op improves start | raw med | finish med | rho(raw,finish) | tok contrast | log signal_frac | log abs_a_ret")
    RA, FI, PAID_RAW, UNP_RAW = [], [], [], []
    V, CL = {}, {}
    zero = 0
    for s in sorted(d, key=int):
        r = d[s][fam]
        ra, fi = r["raw_gain_rel_list"], r["finish_gain_rel_list"]
        RA += ra
        FI += fi
        PAID_RAW += [a for a, f in zip(ra, fi) if f > 0]
        UNP_RAW += [a for a, f in zip(ra, fi) if f <= 0]
        zero += sum(1 for f in fi if abs(f) < 1e-6)
        for g, c in r["verbs"].items():
            V.setdefault(g, Counter()).update(c)
        for g, c in r["call_class"].items():
            CL.setdefault(g, Counter()).update(c)
        L = logm.get(int(s), {})
        print(" | ".join(str(x) for x in (s, r["counts"].get("leaves"), r["raw_gain_share"], r["paid_share_of_valued"],
                                          r["Gp_mean_per_valued_leaf"], r["Gp_mean_per_paid_leaf"], r["D_mean_per_valued_leaf"],
                                          r["rawgain_paid_share"], r["rawgain_op_improves_start_share"], r["raw_gain_rel_median"],
                                          r["finish_gain_rel_median"], spearman(ra, fi), r["tok_contrast_share"],
                                          L.get("dopt/signal_frac/" + fam), L.get("g/abs_a_ret/%s|improve" % fam))))
    med = lambda x: round(sorted(x)[len(x) // 2], 5) if x else None
    print("pooled raw-gain leaves", len(RA), "rho(raw, finish gain)", spearman(RA, FI), "finish gain == 0:", zero,
          "paid", len(PAID_RAW), "raw med paid", med(PAID_RAW), "raw med unpaid", med(UNP_RAW))
    for g, c in CL.items():
        n = sum(c.values()) or 1
        print("call class", g, n, {k: round(v / n, 3) for k, v in c.most_common()})
    for g, c in V.items():
        n = sum(c.values()) or 1
        print("verbs", g, n, {k: round(v / n, 3) for k, v in c.most_common(8)})
