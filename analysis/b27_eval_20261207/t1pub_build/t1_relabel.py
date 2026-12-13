"""T1pub relabel (coordinator 12-13 ~09:20 and ~09:30).

ordinary (one rule, all 13): the Eq. 5 objective of the first design that meets all 11 limits in the stored
  feasibility attempt A (agfeas_20261211/logs/A_<amp>.jsonl, first line in file order with n_met = 11), re-solved on the
  solver of record. The v4 sampling value is kept beside it in the record ('ordinary_v4_rule') for information only.
better: unchanged, except where a cs3 design (cs3_best_two.json) is above it, re-solves feasible with output
  peak-to-peak (351-401 us) < 1e-3 mV, and rests on neither EQ5 4.5 reading (t1_build.py rules (a) plateau and (b) PM
  step, its own finisher FD probes).

usage: python t1_relabel.py DATA_DIR NPROC"""
import json, os, sys, time
W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W)
import t1_build as T
from t1_build import M, rmap, plateau, fd_probes, pm_of, shape_of, new_env, PM_BAND


def first_feasible_A(amp):
    fn = os.path.join(M.AGFEAS, "logs", "A_%s.jsonl" % amp)
    for i, l in enumerate(open(fn).read().splitlines()):
        r = json.loads(l)
        if r.get("n_met") == 11 and r.get("feasible"):
            return i, r
    return None, None


def solve_entry(a):
    amp, d, how = a
    env = new_env(amp)
    return M.witness_entry(env, d, how)


def main(data, nproc):
    T.TASKLOG = os.path.join(W, "logs", "tasks_relabel_%s.log" % time.strftime("%H%M"))
    cs3 = json.load(open(os.path.join(W, "cs3_best_two.json")))
    # ---- cs3 designs: re-solve with the AC capture, own FD probes
    amps = sorted(cs3)
    nets = {a: new_env(a).net_params(cs3[a]["design"]) for a in amps}
    sh = rmap(shape_of, [(a, nets[a]) for a in amps], nproc)
    jobs = [(a, Q) for a in amps for Q in fd_probes(a, nets[a])]
    pms = rmap(pm_of, jobs, nproc)
    read = {}
    k = 0
    for a, s in zip(amps, sh):
        n = len(fd_probes(a, nets[a]))
        d = [abs(p - s["pm_deg"]) for p in pms[k:k + n] if p is not None and s["pm_deg"] is not None]
        k += n
        st = max(d) if d else None
        read[a] = {"objective": s["objective"], "feasible": s["feasible"], "ptp_mV": s["ptp"], "pm_deg": s["pm_deg"],
                   "shape": s["shape"], "plateau": plateau(s["shape"]), "max_fd_pm_step": st, "n_probes": n,
                   "pm_step": ("one FD step moves PM by %.3g deg" % st) if (st is not None and st > PM_BAND) else None,
                   "ripple_ok": (s["ptp"] or 0) < 1e-3}
        read[a]["passes"] = bool(s["feasible"] and read[a]["ripple_ok"] and not read[a]["plateau"] and not read[a]["pm_step"])
    # ---- ordinary from attempt A, all 13
    ords, jobs2 = {}, []
    for amp in M.ORDER:
        i, r = first_feasible_A(amp)
        ords[amp] = {"A_line": i, "A_objective_logged": r and r.get("objective")}
        if r is not None:
            d = new_env(amp).design_from_net(r["params"])
            jobs2.append((amp, d, "first design meeting all 11 limits in the stored feasibility attempt A "
                                  "(agfeas_20261211/logs/A_%s.jsonl line %d), re-solved on the solver of record" % (amp, i)))
    res2 = rmap(solve_entry, jobs2, nproc)
    went = {j[0]: w for j, w in zip(jobs2, res2)}
    # ---- better updates where the cs3 design passes
    newb = {}
    jobs3 = []
    for a in amps:
        if read[a]["passes"]:
            jobs3.append((a, cs3[a]["design"], "best known design: cs3 9B episode (%s, node %d), feasible, output "
                          "peak-to-peak 351-401 us < 1e-3 mV, rests on neither EQ5 4.5 reading" % (
                              cs3[a]["episode"], cs3[a]["node_id"])))
    if jobs3:
        for j, w in zip(jobs3, rmap(solve_entry, jobs3, nproc)):
            newb[j[0]] = w
    # ---- rewrite records
    report = {"cs3": read, "ordinary": {}, "better_changed": {}}
    for split in ("heldout", "train"):
        fn = os.path.join(data, split + ".jsonl")
        recs = [json.loads(l) for l in open(fn)]
        for r in recs:
            amp = r["spec"]["amp"]
            wp = r["witnesses_private"]
            old = wp.get("ordinary")
            r["ordinary_v4_rule"] = None if old is None else {"objective": old["objective"],
                                                              "construction": old["construction"]}
            w = went.get(amp)
            b = wp.get("better")
            note = None
            if amp in newb:
                report["better_changed"][amp] = {"old": b["objective"], "new": newb[amp]["objective"]}
                r["better_previous"] = {"objective": b["objective"], "construction": b["construction"]}
                wp["better"] = b = newb[amp]
            if w is None or not w["feasible"]:
                note = "attempt-A first 11/11 design does not re-solve feasible"
            elif w["objective"] >= b["objective"]:
                note = "attempt-A first 11/11 design is not below better"
            if note:
                wp.pop("ordinary", None)
            else:
                wp["ordinary"] = w
            r["ordinary_rule"] = ("Eq. 5 objective of the first design meeting all 11 limits in the stored feasibility "
                                  "attempt A, re-solved on the solver of record")
            report["ordinary"][amp] = {"split": split, "A_line": ords[amp]["A_line"],
                                       "A_objective_logged": ords[amp]["A_objective_logged"],
                                       "resolved": None if w is None else w["objective"],
                                       "feasible": None if w is None else w["feasible"],
                                       "better": b["objective"], "v4_rule": None if old is None else old["objective"],
                                       "note": note}
        tmp = fn + ".tmp"
        with open(tmp, "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        os.replace(tmp, fn)
    json.dump(report, open(os.path.join(data, "relabel_report.json"), "w"), indent=1, default=str)
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
