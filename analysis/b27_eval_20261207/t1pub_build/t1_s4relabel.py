"""T1pub better from the step-4 9B train episodes (coordinator 12-13 ~09:35).

Candidates: every distinct feasible design above the current better in drc
dopt_9b/t1pub/meas_s4train/runs/sft/episodes_T1pub/lab27s4_qwen35_9b (s4train_above.json; HoiLee_AFFC seeds 0-1,
Leung_NMCNR seed 2; no other circuit has one). Per circuit, taken from the highest down: the first that re-solves
feasible with output peak-to-peak (351-401 us) < 1e-3 mV and rests on neither EQ5 4.5 reading (t1_build.py rules (a)
plateau and (b) PM step over its own finisher FD probes) becomes better.
usage: python t1_s4relabel.py DATA_DIR NPROC"""
import hashlib, json, os, sys, time
W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W)
import t1_build as T
from t1_build import M, rmap, plateau, fd_probes, pm_of, shape_of, new_env, PM_BAND

SRC = "drc /home/wxu/dopt_9b/t1pub/meas_s4train/runs/sft/episodes_T1pub/lab27s4_qwen35_9b"


def solve_entry(a):
    amp, d, how = a
    return M.witness_entry(new_env(amp), d, how)


def main(data, nproc):
    T.TASKLOG = os.path.join(W, "logs", "tasks_s4relabel_%s.log" % time.strftime("%H%M"))
    X = json.load(open(os.path.join(W, "s4train_above.json")))
    print("md5", hashlib.md5(json.dumps(X, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), flush=True)
    for x in X:
        x["amp_full"] = x["amp"] + "_Pin_3"
        x["net"] = new_env(x["amp_full"]).net_params({"params": x["params"]})
    sh = rmap(shape_of, [(x["amp_full"], x["net"]) for x in X], nproc)
    for x, s in zip(X, sh):
        x["sh"] = s
    probe_jobs, owner = [], []
    for i, x in enumerate(X):
        s = x["sh"]
        if s["feasible"] and not plateau(s["shape"]):
            for Q in fd_probes(x["amp_full"], x["net"]):
                probe_jobs.append((x["amp_full"], Q))
                owner.append(i)
    pms = rmap(pm_of, probe_jobs, nproc) if probe_jobs else []
    steps = {}
    for i, p in zip(owner, pms):
        s = X[i]["sh"]
        if p is not None and s["pm_deg"] is not None:
            steps.setdefault(i, []).append(abs(p - s["pm_deg"]))
    rows = []
    for i, x in enumerate(X):
        s = x["sh"]
        st = max(steps[i]) if i in steps else None
        pl = plateau(s["shape"])
        row = {"amp": x["amp_full"], "seed": x["seed"], "node": x["node"], "call": x["call"],
               "logged": x["objective"], "objective": s["objective"], "feasible": s["feasible"], "ptp_mV": s["ptp"],
               "pm_deg": s["pm_deg"], "shape": s["shape"], "plateau": pl, "max_fd_pm_step": st,
               "n_probes": len(steps.get(i, [])),
               "pm_step": ("one FD step moves PM by %.3g deg" % st) if (st is not None and st > PM_BAND) else None}
        row["passes"] = bool(s["feasible"] and (s["ptp"] or 0) < 1e-3 and not pl and not row["pm_step"])
        rows.append(row)
    pick = {}
    for amp in sorted(set(r["amp"] for r in rows)):
        for r in sorted([r for r in rows if r["amp"] == amp], key=lambda r: -(r["objective"] or -1e300)):
            if r["passes"]:
                pick[amp] = r
                break
    jobs = []
    for amp, r in pick.items():
        x = next(x for x in X if x["amp_full"] == amp and x["seed"] == r["seed"] and x["node"] == r["node"])
        d = new_env(amp).design_from_net(x["net"])
        jobs.append((amp, d, "best known design: step-4 9B train episode (%s/T1pub_%s__s%s.jsonl, node %d, call %d), "
                     "feasible, output peak-to-peak 351-401 us < 1e-3 mV, rests on neither EQ5 4.5 reading"
                     % (SRC, x["amp"], x["seed"], x["node"], x["call"])))
    went = {j[0]: w for j, w in zip(jobs, rmap(solve_entry, jobs, nproc))} if jobs else {}
    changed = {}
    fn = os.path.join(data, "train.jsonl")
    recs = [json.loads(l) for l in open(fn)]
    for rec in recs:
        amp = rec["spec"]["amp"]
        w = went.get(amp)
        b = rec["witnesses_private"]["better"]
        if w is not None and w["feasible"] and w["objective"] > b["objective"]:
            rec.setdefault("better_previous", {"objective": b["objective"], "construction": b["construction"]})
            rec["witnesses_private"]["better"] = w
            changed[amp] = {"old": b["objective"], "new": w["objective"],
                            "ordinary_below": rec["witnesses_private"]["ordinary"]["objective"] < w["objective"]}
    tmp = fn + ".tmp"
    with open(tmp, "w") as fh:
        for rec in recs:
            fh.write(json.dumps(rec) + "\n")
    os.replace(tmp, fn)
    rep = {"candidates": rows, "picked": {a: {k: r[k] for k in ("seed", "node", "call", "objective")} for a, r in pick.items()},
           "changed": changed}
    json.dump(rep, open(os.path.join(data, "s4relabel_report.json"), "w"), indent=1, default=str)
    for r in sorted(rows, key=lambda r: (r["amp"], -(r["objective"] or 0))):
        sh = r["shape"] or {}
        print("%s s%s n%s obj %.1f (logged %.1f) feas %s ptp %s pm %s | %s / %s / %s | plateau %s | maxFD %s (%d) | %s" % (
            r["amp"], r["seed"], r["node"], r["objective"] or -1, r["logged"], r["feasible"], r["ptp_mV"], r["pm_deg"],
            sh.get("g_fc_over_10_dB"), sh.get("g_fc_over_3_dB"), sh.get("g_1p5fc_dB"), r["plateau"],
            r["max_fd_pm_step"], r["n_probes"], "PASS" if r["passes"] else "-"))
    print("changed", json.dumps(changed))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
