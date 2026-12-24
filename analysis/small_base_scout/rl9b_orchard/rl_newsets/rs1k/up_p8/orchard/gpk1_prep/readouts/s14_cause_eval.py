"""s14_cause_eval.py OUT: STAGE14_CAUSE items 1, 2, 5 from stored held-out episodes and score tables (stdlib, no solver, no model).
Class (coordinator 12-24) = sheet material per region + rotation per part + board-cell quarter per part and pad ("quarter class");
exact class = the finisher kit's cls_of (sheets + rotations + exact positions), the one the score tables count."""
import collections, glob, importlib.util, json, math, os, re, sys
R9 = "/project/community/wxu2/dopt_b1_9b"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
sp = importlib.util.spec_from_file_location("kit", R9 + "/t4d1_prep/kit/t4d1_score.py")
K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
EV = {"gpk1g28": (R9 + "/gpk1g_eval/meas/runs/sft/episodes_%s/gpk1_qwen35_9b_g28", "score_gpk1g28.json"),
      "fcr1g17": (R9 + "/fcr1_eval/meas/runs/sft/episodes_%s/fcr1_qwen35_9b_g17", "score_fcr1g17.json")}
TAB = R9 + "/gpk1g_eval/tables/"
C = collections.Counter
load = lambda f: [json.loads(l) for l in open(f) if l.strip()]


def quarter(spec, x, y):
    nc, nr = spec["grid_cols"], spec["grid_rows"]
    u, v = float(x) / spec["Lx_mm"] * nc, float(y) / spec["Ly_mm"] * nr
    c, r = min(max(int(u), 0), nc - 1), min(max(int(v), 0), nr - 1)
    return chr(65 + c) + str(r + 1) + "/" + ("N" if v - r >= .5 else "S") + ("E" if u - c >= .5 else "W")


def parts(spec, d):
    x = K.disc(d)
    return (json.dumps(x["mats"], sort_keys=True), json.dumps(x["rots"], sort_keys=True),
            json.dumps({n: quarter(spec, *p[:2]) for n, p in x["pos"].items()}, sort_keys=True)), K.cls_of(x)


def se(v):
    n = len(v); m = sum(v) / n
    return m, (math.sqrt(sum((a - m) ** 2 for a in v) / (n - 1) / n) if n > 1 else float("nan"))


def byprob(E, f):
    g = collections.defaultdict(list)
    for (p, s), e in E.items():
        x = f(e)
        if x is not None:
            g[p].append(x)
    return {p: sum(v) / len(v) for p, v in g.items()}


def main():
    X = {}
    for arm, (d, sc) in EV.items():
        S = {(e["problem_id"], e["seed"]): e for e in json.load(open(TAB + sc))}
        E = {}
        for f in sorted(glob.glob(d % "T4" + "/*.jsonl")):
            L = load(f); h = L[0]; spec = h["problem"]["spec"]; key = (h["problem_id"], h["seed"])
            nodes, seenq, fq, fx = {}, set(), set(), set()
            for r in L:
                if r["type"] == "supplied":
                    n = r["node"]; q, x = parts(spec, n["design"]); nodes[n["id"]] = (q, x); seenq.add(q)
                    ok = n["result"]["feasible"]
                    if ok: fq.add(q); fx.add(x)
            ff, best = (0 if fq else None), None
            mv, kinds, pre, call = [], C(), [], 0
            for r in L:
                if r["type"] != "decision":
                    continue
                o = r["outcome"]; k = o["kind"]; call += int(o.get("charged") or 0)
                bud = r["reply"].get("think_end") == "budget"
                n = r.get("node")
                if ff is not None:
                    kinds[k] += 1; kinds["budget"] += bud
                rec = {"call": call, "kind": k, "budget": bud}
                if k == "solve":
                    a, x = parts(spec, n["design"]); b, y = nodes[n["parent"]]
                    ch = [w for w, u, v in zip(("sheet", "rotation", "quarter"), a, b) if u != v]
                    ok = bool(n["result"]["feasible"]); obj = n["result"]["objective"]
                    imp = ok and (best is None or obj < best)
                    if imp: best = obj
                    rec.update(change=ch, new=a not in seenq, feas=ok, improved=imp, exact=x != y, action=o.get("action_text"),
                               viol=sum(1 for c in n["result"]["constraints"] if (c.get("margin") or 0) < 0), obj=obj)
                    nodes[n["id"]] = (a, x); seenq.add(a)
                    if ff is None: pre.append(rec)
                    else: mv.append(rec)
                    if ok:
                        fq.add(a); fx.add(x)
                        if ff is None: ff = call
                elif ff is None:
                    rec["reason"] = (o.get("reason") or "")[-160:]; pre.append(rec)
            E[key] = {"ff": ff, "fq": len(fq), "fx": len(fx), "mv": mv, "kinds": dict(kinds), "pre": pre, "score": S[key], "foot": L[-1]["score"]}
        X[arm] = E
        print(arm, "episodes", len(E), "| exact feasible classes equal to the score table's in", sum(e["fx"] == e["score"]["classes"] for e in E.values()),
              "| first feasible call equal in", sum(e["ff"] == e["score"]["first_feasible_call"] for e in E.values()))
    A, B = X["gpk1g28"], X["fcr1g17"]
    json.dump({a: {f"{p}__s{s}": {k: v for k, v in e.items() if k not in ("score", "foot")} for (p, s), e in E.items()} for a, E in X.items()}, open(OUT + "/t4_moves.json", "w"))

    def row(name, f, d=2):
        a, b = byprob(A, f), byprob(B, f); P = sorted(set(a) & set(b)); dd = se([a[p] - b[p] for p in P]); x, y = se(list(a.values())), se(list(b.values()))
        print(f"| {name} | {x[0]:.{d}f} ({x[1]:.{d}f}) | {y[0]:.{d}f} ({y[1]:.{d}f}) | {dd[0]:+.{d}f} ({dd[1]:.{d}f}) |")
    ch = lambda e: [m for m in e["mv"] if m["change"]]
    fr = lambda n, m: n / m if m else None
    print("\n## 1\n| per episode | gpk1g28 | fcr1g17 | difference (se over 10 problems) |\n|---|---|---|---|")
    row("first feasible call", lambda e: e["ff"], 1)
    row("distinct feasible quarter classes", lambda e: e["fq"])
    row("distinct feasible exact classes (= finishes)", lambda e: e["fx"])
    row("calls after first feasible: accepted", lambda e: len(e["mv"]), 1)
    for k in ("refused", "malformed", "revisit", "budget"):
        row("... " + k, lambda e: e["kinds"].get(k, 0))
    row("class-changing moves", lambda e: len(ch(e)))
    for k in ("sheet", "rotation", "quarter"):
        row("... with a %s change" % k, lambda e: sum(k in m["change"] for m in e["mv"]))
    row("... into a class not seen before", lambda e: sum(m["new"] for m in ch(e)))
    row("... of these feasible", lambda e: sum(m["new"] and m["feas"] for m in ch(e)))
    row("... class-changing moves that improve the incumbent", lambda e: sum(m["improved"] for m in ch(e)))
    row("same-class moves that improve the incumbent", lambda e: sum(m["improved"] for m in e["mv"] if not m["change"]))
    row("share of accepted calls that stay in the parent's class", lambda e: fr(sum(not m["change"] for m in e["mv"]), len(e["mv"])), 3)
    row("... same, exact class also unchanged (sheet thickness / region k only)", lambda e: fr(sum(not m["exact"] for m in e["mv"]), len(e["mv"])), 3)
    row("share of class-changing moves that are feasible", lambda e: fr(sum(m["feas"] for m in ch(e)), len(ch(e))), 3)
    print("\npooled:", {a: {"accepted": sum(len(e["mv"]) for e in E.values()), "class-changing": sum(len(ch(e)) for e in E.values()),
                            "feasible": sum(m["feas"] for e in E.values() for m in ch(e)), "improving": sum(m["improved"] for e in E.values() for m in ch(e))} for a, E in X.items()})
    print("\n| calls | " + " | ".join(f"{a} class-changing / accepted (share)" for a in X) + " |\n|---|---|---|")
    for lo, hi in ((1, 5), (6, 10), (11, 20), (21, 30), (31, 40)):
        c = []
        for E in X.values():
            m = [x for e in E.values() for x in e["mv"] if lo <= x["call"] <= hi]; n = sum(bool(x["change"]) for x in m)
            c.append(f"{n} / {len(m)} ({n / max(1, len(m)):.2f})")
        print(f"| {lo}-{hi} | " + " | ".join(c) + " |")
    print("\n| episode | " + " | ".join(f"{a}: first feasible; feasible classes; class-changing calls" for a in X) + " |\n|---|---|---|")
    for k in sorted(A):
        print(f"| {k[0][9:]} s{k[1]} | " + " | ".join(f"{E[k]['ff']}; {E[k]['fq']}; {', '.join(str(m['call']) for m in ch(E[k])) or '-'}" for E in X.values()) + " |")
    print("\n| q at call | gpk1g28 finished | fcr1g17 finished | difference | gpk1g28 raw | fcr1g17 raw | difference |\n|---|---|---|---|---|---|---|")
    for c in (5, 10, 20, 30, 40):
        t = []
        for q in ("q_stage", "q_raw"):
            a, b = byprob(A, lambda e: e["score"][q][c]), byprob(B, lambda e: e["score"][q][c]); d = se([a[p] - b[p] for p in a])
            t.append(f"{se(list(a.values()))[0]:.3f} | {se(list(b.values()))[0]:.3f} | {d[0]:+.3f} ({d[1]:.3f})")
        print(f"| {c} | " + " | ".join(t) + " |")
    print("\n## 2\n| board, seed | arm | first feasible call | refused | malformed | infeasible accepted | think budget reached | calls of budget ends | S_40 finished |\n|---|---|---|---|---|---|---|---|---|")
    for b in ("0044", "0108"):
        for s in (0, 1, 2):
            for a, E in X.items():
                e = E[("T4_board_" + b, s)]; k = C(m["kind"] for m in e["pre"])
                print(f"| {b} s{s} | {a} | {e['ff']} | {k['refused']} | {k['malformed']} | {sum(m['kind'] == 'solve' and not m['feas'] for m in e['pre'])} | "
                      f"{sum(m['budget'] for m in e['pre'])} | {', '.join(str(m['call']) for m in e['pre'] if m['budget']) or '-'} | {e['score']['S_stage']:.3f} |")
    print("\nrefusal reasons before feasibility, and first accepted moves")
    for b in ("0044", "0108"):
        for s in (0, 1, 2):
            for a, E in X.items():
                e = E[("T4_board_" + b, s)]
                print(f"- {b} s{s} {a}")
                for m in e["pre"]:
                    if m["kind"] != "solve":
                        print(f"    call {m['call']} {m['kind']}{' budget' if m['budget'] else ''}: {m['reason']}")
                n = 0
                for m in e["pre"] + e["mv"]:
                    if m["kind"] == "solve" and n < 3:
                        n += 1
                        print(f"    ACCEPTED call {m['call']}{' budget' if m['budget'] else ''}: {dict(C(re.findall('([A-Z_]{3,})[(]', m['action'])))} changes {m['change']} feasible {m['feas']} violated {m['viol']} cost {m['obj']} :: {m['action'][:330]}")
    print("\n## 5\n| problem, seed | arm | solve | refused | malformed | divergence | revisit | other | think budget | first feasible | q5 | q10 | q20 | q30 | q40 | S_40 | gpk1g28 behind: first call | behind for good from call |\n|" + "---|" * 18)
    for fam, p in (("T2pub", "T2pub_15"), ("T2pub", "T2pub_21"), ("T3", "T3_cantilever_0244")):
        Q = {a: [] for a in EV}
        for s in (0, 1, 2):
            r = {}
            for a, (d, _) in EV.items():
                L = load((d % fam) + f"/{p}__s{s}.jsonl"); D = [x for x in L if x["type"] == "decision"]
                r[a] = (C(x["outcome"]["kind"] for x in D), sum(x["reply"].get("think_end") == "budget" for x in D), L[-1]["score"]); Q[a].append(L[-1]["score"]["q"])
            g, f = r["gpk1g28"][2]["q"], r["fcr1g17"][2]["q"]
            beh = [c for c in range(len(g)) if g[c] < f[c] - 1e-9]
            good = next((c for c in range(len(g)) if all(g[i] < f[i] - 1e-9 for i in range(c, len(g)))), None)
            for a in EV:
                k, bu, sc = r[a]; q = sc["q"]
                print(f"| {p} s{s} | {a} | {k['solve']} | {k['refused']} | {k['malformed']} | {k['divergence']} | {k['revisit']} | "
                      f"{ {x: n for x, n in k.items() if x not in ('solve', 'refused', 'malformed', 'divergence', 'revisit')} or 0} | {bu} | {sc['first_feasible_call']} | "
                      + " | ".join(f"{q[c]:.3f}" for c in (5, 10, 20, 30, 40)) + f" | {sc['S_B']:.3f} | " + (f"{beh[0] if beh else 'never'} | {good if good is not None else 'not at call 40'} |" if a == "gpk1g28" else " | |"))
        m = {a: [sum(q[c] for q in v) / 3 for c in range(41)] for a, v in Q.items()}; g, f = m["gpk1g28"], m["fcr1g17"]
        print(f"| {p} mean of 3 | gap gpk1g28 - fcr1g17 | " + " | " * 7 + " | " + " | ".join(f"{g[c] - f[c]:+.3f}" for c in (5, 10, 20, 30, 40)) + f" | | {next((c for c in range(41) if g[c] < f[c] - 1e-9), 'never')} | "
              f"{next((c for c in range(41) if all(g[i] < f[i] - 1e-9 for i in range(c, 41))), 'not at call 40')} |")


main()
