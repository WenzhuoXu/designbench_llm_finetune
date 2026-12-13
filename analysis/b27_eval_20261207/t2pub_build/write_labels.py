"""Write the `better` witness into the T2pub records from the label runs, and the per-problem label table.

better = the best feasible design under the reading of record found by any DE / CMA-ES label run of the problem
(finished runs: the run's best; unfinished runs at the cut: the best in its last progress file), re-solved with
the family environment. Runs within 1 % = finished runs whose best is <= 1.01 * better.
usage: python write_labels.py DATA_DIR SRCH_DIR OUT_JSON"""
import glob, json, os, statistics, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "repo"))
import numpy as np
from dopt.families.t2pub_airfoil import env as M
from dopt.families.common import witness_entry


def runs_of(srch, pid):
    out = []
    for cl in sorted(glob.glob(os.path.join(srch, pid, "*.calls.jsonl"))):
        base = cl[: -len(".calls.jsonl")]
        tag = os.path.basename(base).replace("naca0012_", "")
        r = {"run": tag, "algo": tag.split("_")[0]}
        cpu, n, nfail = [], 0, 0
        for line in open(cl):
            try:
                c = json.loads(line)
            except ValueError:
                continue
            n += 1
            cpu.append(float(c.get("c", 0.0)))
            nfail += 0 if c.get("cv") else 1
        r.update({"calls_logged": n, "cpu_calls": cpu, "unconverged": nfail})
        if os.path.exists(base + ".json"):
            j = json.load(open(base + ".json"))
            r.update({"finished": j.get("error") is None, "evals": j.get("evals"), "best": j.get("search_objective"),
                      "best_v": j.get("search_v"), "error": j.get("error"), "wall_s": j.get("search_wall_s")})
        elif os.path.exists(base + ".progress.json"):
            p = json.load(open(base + ".progress.json"))
            r.update({"finished": False, "evals": p.get("n"), "best": p.get("best"), "best_v": p.get("best_v")})
        else:
            r.update({"finished": False, "evals": n, "best": None, "best_v": None})
        out.append(r)
    return out


def main(data, srch, out_json):
    table = []
    for split in ("heldout", "train"):
        fn = os.path.join(data, split + ".jsonl")
        recs = [json.loads(l) for l in open(fn)]
        for rec in recs:
            pid = rec["problem_id"]
            env = M.PubAirfoilEnv()
            env.load(rec)
            runs = runs_of(srch, pid)
            cands = sorted([r for r in runs if r["best"] is not None and r["best_v"] is not None], key=lambda r: r["best"])
            better, src, resolved, skipped = None, None, None, []
            for r in cands:
                v = np.clip(np.asarray(r["best_v"], float), M.LO, M.HI)
                d = M.design_from_v(v)
                w = witness_entry(env, d, "")
                if w["feasible"]:
                    better, src, resolved = w, r, w["objective"]
                    break
                skipped.append((r["run"], r["best"], w["objective"]))
            fin = [r for r in runs if r["finished"]]
            row = {"problem_id": pid, "split": split, "Re": rec["spec"]["Re"],
                   "design0": rec["reading0"]["result"]["objective"], "design0_feasible": rec["reading0"]["result"]["feasible"],
                   "ordinary": (rec["witnesses_private"].get("ordinary") or {}).get("objective"),
                   "better": resolved, "better_from": None if src is None else src["run"],
                   "better_logged": None if src is None else src["best"],
                   "skipped_infeasible_on_resolve": skipped,
                   "runs": len(runs), "finished": len(fin),
                   "finished_by_algo": {a: sum(1 for r in fin if r["algo"] == a) for a in ("cma", "de")},
                   "within_1pct": None if resolved is None else sum(1 for r in fin if r["best"] is not None and r["best"] <= 1.01 * resolved),
                   "finished_bests": sorted([(r["run"], r["best"]) for r in fin], key=lambda t: (t[1] is None, t[1] or 0)),
                   "partial_bests": sorted([(r["run"], r["best"], r["evals"]) for r in runs if not r["finished"]],
                                           key=lambda t: (t[1] is None, t[1] or 0))}
            cpu = [c for r in runs for c in r["cpu_calls"]]
            if cpu:
                row.update({"calls": len(cpu), "cpu_per_call_mean": statistics.mean(cpu), "cpu_per_call_median": statistics.median(cpu),
                            "cpu_per_call_p90": sorted(cpu)[int(0.9 * (len(cpu) - 1))],
                            "cpu_per_40_episode": 40 * statistics.mean(cpu)})
            table.append(row)
            if better is not None:
                nr, nf = len(runs), len(fin)
                better["construction"] = ("best feasible design known under the reading of record over the DE + CMA-ES label "
                                          "runs (library defaults, 2,500*D = 17,500 calls per run, start NACA 0012; %d runs, "
                                          "%d finished, the rest at the cut), re-solved; found by %s" % (nr, nf, src["run"]))
                better["provenance"] = {"source": "search", "runs": nr, "finished": nf, "run": src["run"],
                                        "logged_objective": src["best"],
                                        "srch_dir": os.path.abspath(os.path.join(srch, pid))}
                rec["witnesses_private"]["better"] = better
        tmp = fn + ".tmp"
        with open(tmp, "w") as fh:
            for rec in recs:
                fh.write(json.dumps(rec) + "\n")
        os.replace(tmp, fn)
    json.dump(table, open(out_json, "w"), indent=1)
    for r in table:
        print(r["problem_id"], r["split"], r["Re"], "d0", r["design0"], "ord", r["ordinary"], "better", r["better"],
              "from", r["better_from"], "fin", r["finished"], "/", r["runs"], "within1%", r["within_1pct"],
              "cpu/call %.3f" % r.get("cpu_per_call_mean", float("nan")))


if __name__ == "__main__":
    main(*sys.argv[1:4])
