"""cs3 on T1pub held-out (coordinator 12-13 03:08): per circuit and seed, from the stored episodes (no solves).
  valid   = decisions whose reply parsed into an action the family accepted (outcome solve, divergence = solver
            failure on a legal design, or revisit) over all decisions; the rest by kind (refused, malformed, unfinished)
  first call meeting all 11 limits = smallest counted call whose result has all 11 constraints with margin >= 0
            (checked against the result's feasible flag; any disagreement is counted and printed)
  feasible = counted calls meeting all 11 limits, out of B
  best = largest objective (FOML + FOMS, max) over those calls; against design0 (reading0; infeasible on all four) and
         the better witness, as best / reference (above 1 = higher than the reference). `ordinary` is being rewritten:
         not read.
Three first-call replies verbatim (answer text).
  python readout_t1pub.py EPISODE_DIR PROBLEMS OUT_PREFIX [SID,SID,SID]"""
import collections
import glob
import json
import os
import statistics
import sys

VALID = {"solve", "divergence", "revisit", "archive"}
NLIM = 11
ep_dir, prob_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
pick = (sys.argv[4].split(",") if len(sys.argv) > 4 else [])
P = {}
for l in open(prob_path):
    r = json.loads(l)
    w = r.get("witnesses_private")
    ws = {x.get("name"): x for x in w} if isinstance(w, list) else (w or {})
    b = ws.get("better") or {}
    bv = b.get("objective", b.get("value"))
    if isinstance(bv, dict):
        bv = bv.get("objective")
    r0 = (r.get("reading0") or {}).get("result") or {}
    c0 = r0.get("constraints") or []
    P[r["problem_id"]] = {"d0": r0.get("objective"), "d0_feasible": bool(r0.get("feasible")),
                          "d0_limits_met": sum(1 for c in c0 if (c.get("margin") is not None and c["margin"] >= 0)),
                          "better": bv, "B": int(r.get("budget_B") or 40)}
rows, replies, disagree = [], {}, []
for f in sorted(glob.glob(os.path.join(ep_dir, "**", "*.jsonl"), recursive=True)):
    R = [json.loads(l) for l in open(f)]
    h = R[0]
    if h.get("type") != "header":
        continue
    pid, seed = h["problem_id"], h["seed"]
    D = [r for r in R if r.get("type") == "decision"]
    footer = R[-1] if R[-1].get("type") == "footer" else None
    kinds = collections.Counter(d["outcome"]["kind"] for d in D)
    nvalid = sum(v for k, v in kinds.items() if k in VALID)
    feas_calls, objs, most_met = [], [], 0
    for d in D:
        o, n = d["outcome"], d.get("node") or {}
        res = n.get("result") or {}
        if o["kind"] not in ("solve", "archive") or not res:
            continue
        cs = res.get("constraints") or []
        met = sum(1 for c in cs if (c.get("margin") is not None and c["margin"] >= 0))
        most_met = max(most_met, met)
        all11 = (len(cs) == NLIM and met == NLIM)
        if all11 != bool(res.get("feasible")):
            disagree.append((pid, seed, o.get("call"), met, len(cs), res.get("feasible")))
        if all11 and res.get("objective") is not None:
            feas_calls.append(int(o["call"]))
            objs.append(float(res["objective"]))
    p = P.get(pid, {})
    best = max(objs) if objs else None
    rat = lambda ref: (best / ref) if (best is not None and ref) else None
    th = [d["reply"].get("think_tokens") or 0 for d in D if d.get("reply")]
    fc = [bool(d["reply"].get("forced_close")) for d in D if d.get("reply")]
    rows.append({"problem_id": pid, "seed": seed, "finished": footer is not None,
                 "decisions": len(D), "calls": (footer or {}).get("ledger", {}).get("calls_used"),
                 "valid": nvalid, "valid_share": nvalid / len(D) if D else None, "kinds": dict(kinds),
                 "first_all11_call": min(feas_calls) if feas_calls else None, "feasible_calls": len(feas_calls),
                 "most_limits_met": most_met, "B": p.get("B", 40), "best": best, "design0": p.get("d0"),
                 "design0_feasible": p.get("d0_feasible"), "design0_limits_met": p.get("d0_limits_met"),
                 "better": p.get("better"), "best_over_design0": rat(p.get("d0")), "best_over_better": rat(p.get("better")),
                 "think_median": statistics.median(th) if th else None, "forced_close_share": (sum(fc) / len(fc)) if fc else None,
                 "stop_reason": (footer or {}).get("stop_reason")})
    if D:
        replies[f"{pid}__s{seed}"] = {"answer": D[0]["reply"].get("answer"), "think_tokens": D[0]["reply"].get("think_tokens"),
                                      "forced_close": D[0]["reply"].get("forced_close"), "outcome": D[0]["outcome"]["kind"],
                                      "action_text": D[0]["parsed"].get("action_text"), "error": D[0]["parsed"].get("error")}
f3 = lambda x, k=3: "-" if x is None else ("%.*f" % (k, x))
L = [os.environ.get("TITLE", "# cs3 on T1pub held-out (4 circuits x seeds 0-2, B 40, ngspice 44.2 sky130 tt), stored episodes"), "",
     "| circuit | seed | valid / decisions | other kinds | first call meeting all 11 limits | feasible / B | most limits met | best objective | design0 objective (limits met) | better | best / design0 | best / better | think median | forced close |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted(rows, key=lambda r: (r["problem_id"], r["seed"])):
    other = ", ".join(f"{k} {v}" for k, v in sorted(r["kinds"].items()) if k not in VALID) or "-"
    L.append(f"| {r['problem_id']} | {r['seed']} | {r['valid']}/{r['decisions']} ({f3(r['valid_share'], 2)}) | {other} | "
             f"{r['first_all11_call'] if r['first_all11_call'] is not None else 'none'} | {r['feasible_calls']}/{r['B']} | {r['most_limits_met']}/{NLIM} | "
             f"{f3(r['best'], 1)} | {f3(r['design0'], 1)} ({r['design0_limits_met']}/{NLIM}{', feasible' if r['design0_feasible'] else ''}) | {f3(r['better'], 1)} | "
             f"{f3(r['best_over_design0'])} | {f3(r['best_over_better'])} | {f3(r['think_median'], 0)} | {f3(r['forced_close_share'], 2)} |")
n = len(rows)
if n:
    L += ["", f"Episodes {n} (finished {sum(r['finished'] for r in rows)}); valid share pooled "
          f"{sum(r['valid'] for r in rows) / max(1, sum(r['decisions'] for r in rows)):.3f}; episodes with a call meeting all 11 limits "
          f"{sum(r['feasible_calls'] > 0 for r in rows)}/{n}; best above better in {sum((r['best_over_better'] or 0) > 1 for r in rows)}/{n}; "
          f"feasible-flag disagreements with the 11-limit count: {len(disagree)} {disagree[:5]}"]
L += ["", "## First-call replies (answer text, verbatim)", ""]
for sid in pick:
    x = replies.get(sid)
    if x:
        L += [f"### {sid} (think {x['think_tokens']} tokens, forced close {x['forced_close']}, outcome {x['outcome']})", "", "```", x["answer"] or "", "```", ""]
open(out + ".md", "w").write("\n".join(L) + "\n")
json.dump({"rows": rows, "first_replies": replies, "disagreements": disagree}, open(out + ".json", "w"), indent=1)
print("\n".join(L[:60]))
