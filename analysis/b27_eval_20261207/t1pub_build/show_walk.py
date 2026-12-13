import json, sys, collections
B = json.load(open(sys.argv[1]))
for amp, s in B.items():
    w = s["walk"] or []
    print("==", amp, "chosen", s["chosen"], "walked", len(w), "ordinary feasible %d of %d round2 %s" % (
        s["ordinary_feasible"], s["ordinary_n"], s["ordinary_round2"]))
    print("   reasons:", collections.Counter(("plateau" if x["plateau"] else "") + ("+pmstep" if x["pm_step"] else "")
                                           + ("" if x["feasible"] else "+infeasible") or "pass" for x in w))
    for x in w[: int(sys.argv[2]) if len(sys.argv) > 2 else 6]:
        sh = x["shape"] or {}
        print("   r%-3d %-28s logged %-9.1f resolved %-9s feas %-5s step %-6s | %s %s %s | %s %s" % (
            x["rank"], x["source"], x["objective_logged"], "%.1f" % x["resolved"] if x["resolved"] else None,
            x["feasible"], "%.1f" % x["max_fd_pm_step"] if x["max_fd_pm_step"] is not None else "-",
            sh.get("g_fc_over_10_dB"), sh.get("g_fc_over_3_dB"), sh.get("g_1p5fc_dB"), x["plateau"], x["pm_step"]))
    ok = [x for x in w if x["feasible"] and not x["plateau"] and not x["pm_step"]]
    print("   first passing:", ok[0]["rank"] if ok else None)
    po = [p for p in s["ordinary_pool"]]
    print("   ordinary pool n_met max", max((p["n_met"] for p in po), default=None),
          "feasible objectives", sorted([round(p["objective"]) for p in po if p["feasible"]])[-5:])
    ce, cf = s["cpu_episode"], s["cpu_finish"]
    print("   cpu/call episode mean %.1f median %.1f (n %d); finish mean %.1f (n %d)" % (
        sum(ce) / len(ce), sorted(ce)[len(ce) // 2], len(ce), sum(cf) / max(1, len(cf)), len(cf)))
