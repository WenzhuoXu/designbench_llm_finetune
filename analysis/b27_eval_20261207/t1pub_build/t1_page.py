import json, sys, statistics as st
D = sys.argv[1]
rows, notes = [], []
for split in ("heldout", "train"):
    try:
        recs = [json.loads(l) for l in open("%s/%s.jsonl" % (D, split))]
        B = json.load(open("%s/%s_build.json" % (D, split)))
    except FileNotFoundError:
        continue
    print("\n### %s\n" % split)
    print("| circuit | CL pF | design0 FOML+FOMS | design0 limits met | design0 violated | clamped to box | ordinary | better | better from | excluded above it | CPU-s per call mean / median | per 40-call episode CPU-s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        amp = r["spec"]["amp"]
        b = B[amp]
        res = r["reading0"]["result"]
        cons = res["constraints"]
        nm = sum(1 for c in cons if c["margin"] >= 0)
        vio = [c["name"] for c in cons if c["margin"] < 0]
        wp = r["witnesses_private"]
        o, bb = wp.get("ordinary"), wp.get("better")
        cpu = b["cpu_episode"] + b["cpu_finish"]
        mean, med = st.mean(cpu), st.median(cpu)
        f = lambda x: "%.4g" % x if isinstance(x, (int, float)) else "–"
        print("| %s | %s | %s | %d/11 | %s | %s | %s | %s | %s | %d | %.1f / %.1f | %.0f |" % (
            amp.replace("_Pin_3", ""), f(r["spec"]["CL_pF"]), f(res["objective"]), nm, ", ".join(vio) or "–",
            ", ".join(r.get("design0_clamped") or []) or "none",
            f(o["objective"]) if o else "none feasible (%d sizings)" % b["ordinary_n"],
            f(bb["objective"]) if bb else "–", b["chosen"], b["n_excluded"], mean, med, 40 * mean))
        if not o:
            from collections import Counter
            best = max(b["ordinary_pool"], key=lambda p: p["n_met"])
            cnt = Counter(v for p in b["ordinary_pool"] for v in p["violated"])
            notes.append("%s ordinary: none of %d sizings feasible; most limits met %d/11; limits most often missed: %s" % (
                amp, b["ordinary_n"], best["n_met"], ", ".join("%s %d" % kv for kv in cnt.most_common(4))))
        else:
            notes.append("%s ordinary: %d of %d sizings feasible%s" % (amp, b["ordinary_feasible"], b["ordinary_n"],
                                                                        " (round 2 used)" if b["ordinary_round2"] else ""))
        ex = [w for w in b["walk"] if w["objective_logged"] > (bb["objective"] if bb else -1) + 1e-6 and w["feasible"]]
        for w in ex[:3]:
            notes.append("  %s excluded %s %.6g: %s" % (amp, w["source"], w["objective_logged"],
                                                     "; ".join(x for x in (w["plateau"] and "plateau " + w["plateau"],
                                                                           w["pm_step"]) if x)))
        if len(ex) > 3:
            notes.append("  %s ... %d excluded in all" % (amp, len(ex)))
        for k, v in b["probed"].items():
            notes.append("  %s probed %s: %d FD probes, max |dPM| %.3g deg" % (amp, k, v["n"], v["max_dpm"]))
print()
for n in notes:
    print(n)
