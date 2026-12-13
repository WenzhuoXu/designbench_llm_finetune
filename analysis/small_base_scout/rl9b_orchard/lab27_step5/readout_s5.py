"""lab27 step 5 held-out readout (coordinator 12-13; readout_t4r2.py with objective labels, used for T4 v4.2 and T2pub): per problem and seed, from the stored episodes (no solves).
  valid   = decisions whose reply parsed into an action the family accepted (outcome solve, divergence = solver
            failure on a legal design, or revisit) over all decisions; the rest by kind (refused, malformed, unfinished)
  first feasible call = smallest counted call whose design is feasible (design0 is not a call)
  feasible = counted calls with a feasible design, out of B
  best = smallest feasible objective (objective of record, min: T4 cost USD, T2pub CD) over the episode's calls; against design0 (reading0) and the
         ordinary witness, as best / reference (below 1 = cheaper)
Three first-call replies verbatim (answer text). S_B waits for the better witness.
  python readout_t2pub.py EPISODE_DIR PROBLEMS OUT_PREFIX [SID,SID,SID]"""
import collections
import glob
import json
import os
import statistics
import sys

VALID = {"solve", "divergence", "revisit", "archive"}
ep_dir, prob_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
pick = (sys.argv[4].split(",") if len(sys.argv) > 4 else [])
P = {}
for l in open(prob_path):
    r = json.loads(l)
    w = r.get("witnesses_private")
    ws = {x.get("name"): x for x in w} if isinstance(w, list) else (w or {})
    o = ws.get("ordinary") or {}
    ov = o.get("objective", o.get("value"))
    if isinstance(ov, dict):
        ov = ov.get("objective")
    r0 = (r.get("reading0") or {}).get("result") or {}
    P[r["problem_id"]] = {"d0": r0.get("objective") if r0.get("feasible") else None, "d0_feasible": bool(r0.get("feasible")),
                          "ordinary": ov, "ordinary_entry": {k: v for k, v in o.items() if k not in ("design",)},
                          "B": int(r.get("budget_B") or 40), "Re": ("headroom" if r0.get("feasible") else "repair")}
rows, replies = [], {}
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
    feas_calls, objs = [], []
    for d in D:
        o, n = d["outcome"], d.get("node") or {}
        res = n.get("result") or {}
        if o["kind"] in ("solve", "archive") and res.get("feasible") and res.get("objective") is not None:
            feas_calls.append(int(o["call"]))
            objs.append(float(res["objective"]))
    p = P.get(pid, {})
    best = min(objs) if objs else None
    rat = lambda ref: (best / ref) if (best is not None and ref) else None
    th = [d["reply"].get("think_tokens") or 0 for d in D if d.get("reply")]
    fc = [bool(d["reply"].get("forced_close")) for d in D if d.get("reply")]
    rows.append({"problem_id": pid, "seed": seed, "Re": p.get("Re"), "finished": footer is not None,
                 "decisions": len(D), "calls": (footer or {}).get("ledger", {}).get("calls_used"),
                 "valid": nvalid, "valid_share": nvalid / len(D) if D else None, "kinds": dict(kinds),
                 "first_feasible_call": min(feas_calls) if feas_calls else None, "feasible_calls": len(feas_calls),
                 "B": p.get("B", 40), "best": best, "design0": p.get("d0"), "design0_feasible": p.get("d0_feasible"),
                 "ordinary": p.get("ordinary"), "best_over_design0": rat(p.get("d0")), "best_over_ordinary": rat(p.get("ordinary")),
                 "think_median": statistics.median(th) if th else None, "forced_close_share": (sum(fc) / len(fc)) if fc else None,
                 "stop_reason": (footer or {}).get("stop_reason")})
    if D:
        replies[f"{pid}__s{seed}"] = {"answer": D[0]["reply"].get("answer"), "think_tokens": D[0]["reply"].get("think_tokens"),
                                      "forced_close": D[0]["reply"].get("forced_close"), "outcome": D[0]["outcome"]["kind"],
                                      "action_text": D[0]["parsed"].get("action_text"), "error": D[0]["parsed"].get("error")}
f3 = lambda x, k=3: "-" if x is None else ("%.*f" % (k, x))
L = [os.environ.get("TITLE", "# cs3 on T4 v4.2 held-out, solver rev2 (10 problems x seeds 0-2, B 40), stored episodes"), "",
     "| problem | start | seed | valid / decisions | other kinds | first feasible call | feasible / B | best objective | design0 objective | ordinary objective | best / design0 | best / ordinary | think median | forced close |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted(rows, key=lambda r: (r["problem_id"], r["seed"])):
    other = ", ".join(f"{k} {v}" for k, v in sorted(r["kinds"].items()) if k not in VALID) or "-"
    L.append(f"| {r['problem_id']} | {r['Re']} | {r['seed']} | {r['valid']}/{r['decisions']} ({f3(r['valid_share'], 2)}) | {other} | "
             f"{r['first_feasible_call'] if r['first_feasible_call'] is not None else 'none'} | {r['feasible_calls']}/{r['B']} | "
             f"{f3(r['best'], 5)} | {f3(r['design0'], 5) if r['design0_feasible'] else 'infeasible'} | {f3(r['ordinary'], 5)} | "
             f"{f3(r['best_over_design0'])} | {f3(r['best_over_ordinary'])} | {f3(r['think_median'], 0)} | {f3(r['forced_close_share'], 2)} |")
n = len(rows)
if n:
    L += ["", f"Episodes {n} (finished {sum(r['finished'] for r in rows)}); valid share pooled "
          f"{sum(r['valid'] for r in rows) / max(1, sum(r['decisions'] for r in rows)):.3f}; episodes with a feasible call "
          f"{sum(r['feasible_calls'] > 0 for r in rows)}/{n}; best below design0 in "
          f"{sum((r['best_over_design0'] or 9) < 1 for r in rows)}/{sum(r['design0_feasible'] for r in rows)} episodes with a feasible design0; "
          f"best below ordinary in {sum((r['best_over_ordinary'] or 9) < 1 for r in rows)}/{n}."]
L += ["", "## First-call replies (answer text, verbatim)", ""]
for sid in pick:
    x = replies.get(sid)
    if x:
        L += [f"### {sid} (think {x['think_tokens']} tokens, forced close {x['forced_close']}, outcome {x['outcome']})", "", "```", x["answer"] or "", "```", ""]
open(out + ".md", "w").write("\n".join(L) + "\n")
json.dump({"rows": rows, "first_replies": replies, "ordinary_entry_example": next(iter(P.values()))["ordinary_entry"]},
          open(out + ".json", "w"), indent=1)
print("\n".join(L[:60]))
