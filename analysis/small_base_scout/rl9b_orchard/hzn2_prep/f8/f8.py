"""Readout F8 (coordinator messages after F0+F1 and after F2-F7), from out_f/f_table.jsonl only (no new runs).
 3. feasible-phase PLACEMENT share (pure PLACEMENT calls, and calls with any PLACEMENT sub-action) and T3
    class-change-after-miss share, per policy; charged calls per episode these take, by family.
 A. T1 / T2 element split: call share, hit, median step, df/hit by element kind (T1 verb; T2 MOVE_CP by surface and
    coefficient-index third, and the global verbs), T2 global vs single-coefficient; after a hit / miss: same element
    continued (repeat), reversed, switched element.
 C. f >= 1 rows kept apart: T4 / T3 SIZING, STRUCTURE, and the two most frequent mixed bundles per family.
 D. feasible-phase PLACEMENT calls per episode (teacher, cs3 on train) and the S_B they would be worth at the family's
    mean per-call df of the other classes in the same phase. S_B = 0.7 mean(q_1..q_B) + 0.3 q_B with
    q = 0.5 + 0.5 clip(f, 0, 1) (harness score.py): a gain g at call c adds 0.5 min(g, 1 - f_before)(0.7 (B-c+1)/B + 0.3);
    at f >= 1 q is saturated, so worth there is 0 in S_B (given in f units)."""
import json
import sys
from collections import Counter, defaultdict

T = sys.argv[1] if len(sys.argv) > 1 else "out_f/f_table.jsonl"
rows = [json.loads(l) for l in open(T)]
POLS = [("train", "teacher"), ("train", "cs3"), ("heldout", "cs3"), ("heldout", "run2_g40"), ("heldout", "run2k_g32"),
        ("heldout", "rl27b_g24")]
B = 40
eps = defaultdict(list)
for r in rows:
    eps[(r["set"], r["policy"], r["fam"], r["pid"])].append(r)
for k in eps:
    eps[k].sort(key=lambda r: r["t"])


def med(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def f(x, d=3):
    return "-" if x is None else ("%.*f" % (d, x))


def dfk(st):
    return "df_tr" if st == "train" else "df_rec"


def has_pla(r):
    return "PLACEMENT" in (r.get("sub_cls") or [])


print("# Readout F8\n")
# ---------- 3: placement share in feasible phase, T3 class change after miss ----------
print("## 3. Feasible-phase PLACEMENT and T3 class change after a miss\n")
print("Feasible phase = incumbent feasible (f < 1 or f >= 1). PLACEMENT = T3 MOVE_JOINT, T4 PLACE / MOVE_SINK / ROTATE; "
      "'any' counts bundles that contain a placement sub-action. Per episode = mean over the policy's episodes of the family.\n")
print("| fam | set | policy | episodes | feas. calls | PLACEMENT share | any-PLA share | PLA hit | PLA calls/ep | any-PLA calls/ep | PLA calls/ep f<1 | PLA calls/ep f>=1 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for fam in ("T3", "T4"):
    for st, pol in POLS:
        E = [rr for (s, p, fm, _), rr in eps.items() if s == st and p == pol and fm == fam]
        if not E:
            continue
        fc = [r for rr in E for r in rr if r["charged"] and r["phase"] != "infeasible"]
        pla = [r for r in fc if r["cls"] == "PLACEMENT"]
        anyp = [r for r in fc if has_pla(r)]
        n = len(E)
        print("| %s | %s | %s | %d | %d | %s | %s | %s | %s | %s | %s | %s |" % (
            fam, st, pol, n, len(fc), f(len(pla) / len(fc) if fc else None), f(len(anyp) / len(fc) if fc else None),
            f(mean([1.0 if r.get("hit") else 0.0 for r in pla])), f(len(pla) / n, 2), f(len(anyp) / n, 2),
            f(sum(1 for r in pla if r["phase"] == "f<1") / n, 2), f(sum(1 for r in pla if r["phase"] == "f>=1") / n, 2)))
print()
print("T3: after a charged miss, the next charged call's class differs from the missed call's (MULTI counts as its own class).\n")
print("| set | policy | phase of the miss | misses followed | class change share | change hit | same-class hit | change calls/ep |")
print("|---|---|---|---|---|---|---|---|")
for st, pol in POLS:
    E = [rr for (s, p, fm, _), rr in eps.items() if s == st and p == pol and fm == "T3"]
    if not E:
        continue
    for ph in ("all", "infeasible", "feasible"):
        pairs = []
        for rr in E:
            ch = [r for r in rr if r["charged"]]
            for a, b in zip(ch, ch[1:]):
                if a.get("hit"):
                    continue
                if ph == "infeasible" and a["phase"] != "infeasible":
                    continue
                if ph == "feasible" and a["phase"] == "infeasible":
                    continue
                pairs.append((a, b))
        chg = [b for a, b in pairs if b["cls"] != a["cls"]]
        same = [b for a, b in pairs if b["cls"] == a["cls"]]
        print("| %s | %s | %s | %d | %s | %s | %s | %s |" % (
            st, pol, ph, len(pairs), f(len(chg) / len(pairs) if pairs else None), f(mean([1.0 if b.get("hit") else 0.0 for b in chg])),
            f(mean([1.0 if b.get("hit") else 0.0 for b in same])), f(len(chg) / len(E), 2)))
print()
print("cs3 charged calls per episode by family (all phases; feasible-phase PLACEMENT; T3 class changes after a miss):\n")
print("| set | fam | episodes | charged/ep | feasible charged/ep | PLACEMENT (feasible)/ep | any-PLA (feasible)/ep | T3 class change after miss/ep |")
print("|---|---|---|---|---|---|---|---|")
for st in ("train", "heldout"):
    for fam in ("T1", "T2", "T3", "T4"):
        E = [rr for (s, p, fm, _), rr in eps.items() if s == st and p == "cs3" and fm == fam]
        if not E:
            continue
        n = len(E)
        ch = [r for rr in E for r in rr if r["charged"]]
        fc = [r for r in ch if r["phase"] != "infeasible"]
        cc = 0
        if fam == "T3":
            for rr in E:
                c2 = [r for r in rr if r["charged"]]
                cc += sum(1 for a, b in zip(c2, c2[1:]) if not a.get("hit") and b["cls"] != a["cls"])
        print("| %s | %s | %d | %s | %s | %s | %s | %s |" % (st, fam, n, f(len(ch) / n, 1), f(len(fc) / n, 1),
              f(sum(1 for r in fc if r["cls"] == "PLACEMENT") / n, 2), f(sum(1 for r in fc if has_pla(r)) / n, 2),
              f(cc / n, 2) if fam == "T3" else "-"))
print()

# ---------- A: T1 / T2 element split ----------
print("## A. T1 / T2: which element, step, global vs single, what follows a hit / miss\n")


def ekind(r):
    fam = r["fam"]
    v = r.get("verbs") or []
    if fam == "T1":
        return "+".join(v) if v else "none"
    if r.get("global") and not any(x == "MOVE_CP" for x in v):
        return "global:" + "+".join(v)
    if v == ["MOVE_CP"]:
        els = r.get("elements") or []
        surf = sorted({e.split(".")[0] for e in els})
        idx = [int(e.split(".")[1]) for e in els if e.split(".")[1].isdigit()]
        return "MOVE_CP %s" % ("+".join(surf) if surf else "?")
    return ("+".join(v) if v else "none") if all(x != "MOVE_CP" for x in v) else "MOVE_CP+" + "+".join(x for x in v if x != "MOVE_CP")


ncp = Counter()
for r in rows:
    if r["fam"] == "T2":
        for e in r.get("elements") or []:
            a, b = e.split(".")[0], e.split(".")[1]
            if a in ("upper", "lower") and b.isdigit():
                ncp[a] = max(ncp[a], int(b) + 1)


def third(r):
    out = set()
    for e in r.get("elements") or []:
        a, b = e.split(".")[0], e.split(".")[1]
        if a in ("upper", "lower") and b.isdigit() and ncp[a]:
            out.add(("LE", "mid", "TE")[min(2, 3 * int(b) // ncp[a])])
    return "+".join(sorted(out)) if out else None


print("T2 coefficient count per surface (max index + 1 seen):", dict(ncp), "\n")
for fam in ("T1", "T2"):
    print("### %s by element kind (charged calls; improve = feasible phase)\n" % fam)
    print("| set | policy | group | kind | share | hit | median step | df/hit |")
    print("|---|---|---|---|---|---|---|---|")
    for st, pol in POLS:
        for g in ("repair", "improve"):
            ch = [r for (s, p, fm, _), rr in eps.items() if s == st and p == pol and fm == fam for r in rr
                  if r["charged"] and (r["phase"] == "infeasible") == (g == "repair")]
            if not ch:
                continue
            kc = Counter(ekind(r) for r in ch)
            for k, n in kc.most_common(8):
                cc = [r for r in ch if ekind(r) == k]
                hits = [r for r in cc if r.get("hit")]
                print("| %s | %s | %s | %s | %s | %s | %s | %s |" % (st, pol, g, k, f(n / len(ch)), f(len(hits) / len(cc)),
                      f(med([r.get("step") for r in cc])), f(mean([r.get(dfk(st)) for r in hits])) if g == "improve" else "-"))
    print()
print("### T2 MOVE_CP by coefficient-index third (single-surface or both; charged, improve phase)\n")
print("| set | policy | third | share of MOVE_CP | hit | median step |")
print("|---|---|---|---|---|---|")
for st, pol in POLS:
    cc = [r for (s, p, fm, _), rr in eps.items() if s == st and p == pol and fm == "T2" for r in rr
          if r["charged"] and r["phase"] != "infeasible" and (r.get("verbs") or []) == ["MOVE_CP"]]
    if not cc:
        continue
    tc = Counter(third(r) for r in cc)
    for k, n in tc.most_common(7):
        c2 = [r for r in cc if third(r) == k]
        print("| %s | %s | %s | %s | %s | %s |" % (st, pol, k, f(n / len(cc)), f(mean([1.0 if r.get("hit") else 0.0 for r in c2])),
                                                f(med([r.get("step") for r in c2]))))
print()
print("### T2 global (SCALE_THICKNESS / SET_CAMBER in the call) vs single-coefficient calls (charged)\n")
print("| set | policy | group | global share | global hit | single hit | global df/hit | single df/hit |")
print("|---|---|---|---|---|---|---|---|")
for st, pol in POLS:
    for g in ("repair", "improve"):
        ch = [r for (s, p, fm, _), rr in eps.items() if s == st and p == pol and fm == "T2" for r in rr
              if r["charged"] and (r["phase"] == "infeasible") == (g == "repair")]
        if not ch:
            continue
        gl = [r for r in ch if r.get("global")]
        si = [r for r in ch if not r.get("global")]
        hr = lambda v: mean([1.0 if r.get("hit") else 0.0 for r in v])
        print("| %s | %s | %s | %s | %s | %s | %s | %s |" % (st, pol, g, f(len(gl) / len(ch)), f(hr(gl)), f(hr(si)),
              f(mean([r.get(dfk(st)) for r in gl if r.get("hit")])) if g == "improve" else "-",
              f(mean([r.get(dfk(st)) for r in si if r.get("hit")])) if g == "improve" else "-"))
print()


def rel(a, b):
    ea, eb = set(a.get("elements") or []), set(b.get("elements") or [])
    common = ea & eb
    if not common:
        return "switched"
    for e in common:
        da, db = set(a["dirs"].get(e, [])), set(b["dirs"].get(e, []))
        for x in da:
            if x.startswith("set:"):
                if x not in db:
                    return "reversed"
                continue
            opp = x[:-1] + ("-" if x.endswith("+") else "+")
            if opp in db:
                return "reversed"
        if not (da & db):
            return "reversed"
    return "continued"


print("### T1 / T2: next charged call after a hit / a miss (same element continued, reversed, switched element)\n")
print("| fam | set | policy | after | n | continued | reversed | switched | hit if continued | hit if reversed | hit if switched |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for fam in ("T1", "T2"):
    for st, pol in POLS:
        acc = {"hit": defaultdict(list), "miss": defaultdict(list)}
        for (s, p, fm, _), rr in eps.items():
            if s != st or p != pol or fm != fam:
                continue
            ch = [r for r in rr if r["charged"] and "elements" in r]
            for a, b in zip(ch, ch[1:]):
                acc["hit" if a.get("hit") else "miss"][rel(a, b)].append(b)
        for w in ("hit", "miss"):
            n = sum(len(v) for v in acc[w].values())
            if not n:
                continue
            hr = lambda v: mean([1.0 if r.get("hit") else 0.0 for r in v])
            print("| %s | %s | %s | %s | %d | %s | %s | %s | %s | %s | %s |" % (fam, st, pol, w, n,
                  *(f(len(acc[w][k]) / n) for k in ("continued", "reversed", "switched")),
                  *(f(hr(acc[w][k])) for k in ("continued", "reversed", "switched"))))
print()

# ---------- C: f >= 1 rows ----------
print("## C. f >= 1, T3 / T4 classes and the two main mixed bundles kept apart (charged calls)\n")
print("| fam | set | policy | row | calls | share of calls | hit | df/hit | df share |")
print("|---|---|---|---|---|---|---|---|---|")
for fam in ("T3", "T4"):
    for st, pol in POLS:
        ch = [r for (s, p, fm, _), rr in eps.items() if s == st and p == pol and fm == fam for r in rr
              if r["charged"] and r["phase"] == "f>=1"]
        if not ch:
            continue
        k = dfk(st)
        tot = sum(r.get(k) or 0 for r in ch if r.get("hit"))
        bund = Counter("+".join(r["sub_cls"]) for r in ch if r["cls"] == "MULTI")
        rowsel = [("SIZING", lambda r: r["cls"] == "SIZING"), ("STRUCTURE", lambda r: r["cls"] == "STRUCTURE"),
                  ("PLACEMENT", lambda r: r["cls"] == "PLACEMENT")]
        for bn, _ in bund.most_common(2):
            rowsel.append(("MULTI " + bn, (lambda bn: lambda r: r["cls"] == "MULTI" and "+".join(r["sub_cls"]) == bn)(bn)))
        rowsel.append(("other MULTI", lambda r: r["cls"] == "MULTI" and "+".join(r["sub_cls"]) not in dict(bund.most_common(2))))
        for name, sel in rowsel:
            cc = [r for r in ch if sel(r)]
            if not cc:
                continue
            hits = [r for r in cc if r.get("hit")]
            print("| %s | %s | %s | %s | %d | %s | %s | %s | %s |" % (fam, st, pol, name, len(cc), f(len(cc) / len(ch)),
                  f(len(hits) / len(cc)), f(mean([r.get(k) for r in hits])),
                  f(sum(r.get(k) or 0 for r in hits) / tot) if tot > 0 else "-"))
print()

# ---------- D: placement calls per episode and their S_B worth ----------
print("## D. Feasible-phase PLACEMENT calls per episode and the S_B they would be worth at the other classes' mean per-call df\n")
print("Mean per-call df of the other classes = summed df_tr over the family's feasible-phase non-PLACEMENT charged calls "
      "(hits and misses) / their number, per phase (f < 1, f >= 1), same policy. S_B worth per episode = sum over the "
      "episode's PLACEMENT calls at f < 1 of 0.5 min(g, 1 - f_before)(0.7 (B - c + 1)/B + 0.3), B = 40; at f >= 1 the "
      "S_B worth is 0 (q saturated) and the f worth is calls x g. Pure PLACEMENT calls.\n")
print("| fam | policy | episodes | PLA calls/ep f<1 | PLA calls/ep f>=1 | g f<1 (other classes) | g f>=1 | S_B worth/ep (f<1) | f worth/ep (f>=1) | actual PLA df/ep |")
print("|---|---|---|---|---|---|---|---|---|---|")
for fam in ("T3", "T4"):
    for st, pol in (("train", "teacher"), ("train", "cs3")):
        E = [rr for (s, p, fm, _), rr in eps.items() if s == st and p == pol and fm == fam]
        n = len(E)
        fc = [r for rr in E for r in rr if r["charged"] and r["phase"] != "infeasible"]
        g = {}
        for ph in ("f<1", "f>=1"):
            oth = [r for r in fc if r["phase"] == ph and r["cls"] != "PLACEMENT" and r.get("df_tr") is not None]
            g[ph] = sum(max(0.0, r["df_tr"]) for r in oth) / len(oth) if oth else None
        sb, fw, act = 0.0, 0.0, 0.0
        n1 = n2 = 0
        for r in fc:
            if r["cls"] != "PLACEMENT":
                continue
            act += max(0.0, r.get("df_tr") or 0.0)
            if r["phase"] == "f<1":
                n1 += 1
                fb = r.get("f_before") or 0.0
                sb += 0.5 * min(g["f<1"] or 0.0, max(0.0, 1.0 - fb)) * (0.7 * (B - r["call"] + 1) / B + 0.3)
            else:
                n2 += 1
                fw += g["f>=1"] or 0.0
        print("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (fam, pol, n, f(n1 / n, 2), f(n2 / n, 2), f(g["f<1"], 4),
              f(g["f>=1"], 4), f(sb / n, 4), f(fw / n, 3), f(act / n, 4)))
