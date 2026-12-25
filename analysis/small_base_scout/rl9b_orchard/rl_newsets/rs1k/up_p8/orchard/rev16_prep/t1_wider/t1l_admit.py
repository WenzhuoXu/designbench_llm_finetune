"""t1l_admit.py RELEASE_DIR OUT_DIR WORKERS (path stage 16, 12-24; REV16_ORDER.md "T1 wider pool", cell T1L): admission of LOADBench's two- and
three-stage op-amps as target-specified sizing tasks. One task per row of a topology's FinalPOFtest.csv:
  targets   the 12 stored objectives, each no worse than this backend's reading of the row's own sizing, in the direction of the release's
            inverse_sizing.py (METRIC_DIRECTION; signed and exact, no tolerance), plus the paper's Table 2 and every sizing rule
  left out  a row whose own sizing does not re-solve with all 12 objectives read, Table 2 and all sizing rules met
  start     a row of the same topology's FinalPOFtrain.csv in the order sha256(task id | row), re-solved; a start that misses no target line, or
            gives no reading, is passed over for the next one
Solves: the project's LoadbenchEnv (the release's bench, extractor, sizing rules and library, ngspice 44.2), no objective.

OUT_DIR/solve_<k>.jsonl   {topology, split, row, perf, rules_ok, n_rules, failure, seconds} (resumable: a stored solve is not run again)
OUT_DIR/tasks.jsonl       one line per test row: admitted, why, targets, start row, lines missed by the start with both values
OUT_DIR/box.json          observed range per parameter kind over the release's stored rows (all_sims_head.csv, FinalPOFfull.csv)
OUT_DIR/summary.json      counts"""
import collections
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import statistics as st
import sys
import time

LINES = [("dc_gain", "dc_gain", 1), ("ft", "ft", 1), ("p", "P", -1), ("phasemargin", "phaseMargin", 1), ("sr_neg", "SR_neg", -1), ("sr_pos", "SR_pos", 1),
         ("voffset", "Voffset", -1), ("icmr_min", "icmr_min", -1), ("icmr_max", "icmr_max", 1), ("vout_min", "vout_min", -1), ("vout_max", "vout_max", 1),
         ("area", "area", -1)]
TABLE2 = [("area", "<=", 8000), ("CMRR", ">=", 40), ("dc_gain", ">=", 0), ("ft", ">=", 1000), ("icmr_max", ">=", 1.0), ("icmr_min", "<=", 1.1), ("P", "<=", 1),
          ("phaseMargin", ">=", 50), ("phaseMargin", "<=", 90), ("PSRR", ">=", 40), ("SR_neg", "<=", 0), ("SR_pos", ">=", 0), ("vout_max", ">=", 1.1),
          ("vout_min", "<=", 1.0)]
STAGES = ("TwoStageOpAmps", "ThreeStageOpAmps")


def val(perf, k):
    v = perf.get(k)
    return v if v is not None and math.isfinite(v) and abs(v) < 1e12 else None


def table2(perf):
    out = []
    for k, op, lim in TABLE2:
        v = val(perf, k)
        if v is None or not (v >= lim if op == ">=" else v <= lim):
            out.append(f"{k} {op} {lim}")
    return out


def missed(perf, tgt):
    out = []
    for c, k, d in LINES:
        v = val(perf, k)
        if v is None or not (v >= tgt[c] if d > 0 else v <= tgt[c]):
            out.append(c)
    return out


def solve(a):
    stage, top, split, i, row = a
    from dopt.families.t1_analog import records as RC
    o = {"topology": top, "stage": stage, "split": split, "row": i}
    t0 = time.time()
    try:
        par = {k: float(v) for k, v in row.items() if k.startswith("param_")}
        env = RC.LoadbenchEnv()
        p = {"problem_id": f"T1L:{top}", "family": "T1", "spec": {}, "constraints": [], "objective": {}, "solver": {}, "meta": {"topology": top, "stages_zip": stage + ".zip"},
             "design0": {"format": "loadbench_params", "params": par}}
        env.load(p)
        assert env.kinds and set(env.kinds) <= set(par), f"free parameters not in the row: {sorted(set(env.kinds) - set(par))[:6]}"   # the csv also lists every parameter
        # the bench ties to another device; in every row of both splits those columns equal the parameter they are tied to
        vals, nat, fail = env._metrics(env.design0_params())
        o.update(perf=nat.get("perf"), rules_ok=vals.get("sizing_rules"), failure=fail, rules=[x for x in nat.get("extra_lines") or [] if x.startswith("sizing")])
    except Exception as e:                                        # noqa: BLE001
        o.update(perf=None, rules_ok=None, failure="error: %r" % (e,))
    o["seconds"] = time.time() - t0
    return o


def usable(o):
    return o["failure"] is None and o["perf"] and all(val(o["perf"], k) is not None for _c, k, _d in LINES)


def box(a):
    f = a
    r = {}
    with open(f, newline="") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                if k and k.startswith("param_") and v:
                    kind = "C" if k.startswith("param_c") else k[6].upper()
                    x = float(v)
                    q = r.setdefault(kind, [x, x, 0])
                    q[0], q[1], q[2] = min(q[0], x), max(q[1], x), q[2] + 1
    return f, r


def main():
    rel, out, nw = sys.argv[1], sys.argv[2], int(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    D, files, no_csv = {}, [], []
    for s in STAGES:
        for top in sorted(os.listdir(f"{rel}/{s}")):
            d = f"{rel}/{s}/{top}"
            if not (os.path.exists(d + "/FinalPOFtest.csv") and os.path.exists(d + "/FinalPOFtrain.csv")):
                no_csv.append(f"{s}/{top}")
                continue
            D[top] = (s, *(list(csv.DictReader(open(f"{d}/FinalPOF{x}.csv", newline=""))) for x in ("test", "train")))
            files += [f"{d}/{x}" for x in ("all_sims_head.csv", "FinalPOFfull.csv") if os.path.exists(f"{d}/{x}")]
    S = {}
    for f in sorted(os.listdir(out)):
        if f.startswith("solve_"):
            for l in open(f"{out}/{f}"):
                if l.endswith("\n"):
                    r = json.loads(l)
                    S[(r["topology"], r["split"], r["row"])] = r
    print(f"{len(D)} topologies with a test split, {len(no_csv)} without: {no_csv}; {len(S)} solves stored", flush=True)
    log = open(f"{out}/solve_{int(time.time())}.jsonl", "w")
    tasks = [(top, i) for top in D for i in range(len(D[top][1]))]
    order = {}
    for top, i in tasks:
        tid = f"T1L:{top}:test:{i:05d}"
        order[(top, i)] = sorted(range(len(D[top][2])), key=lambda j: hashlib.sha256(f"{tid}|{j}".encode()).hexdigest())
    with mp.get_context("spawn").Pool(nw, maxtasksperchild=200) as pool:
        if not os.path.exists(f"{out}/box.json"):
            b, per = {}, {}
            for f, r in pool.imap_unordered(box, files):
                per[os.path.relpath(f, rel)] = r
                for k, (lo, hi, n) in r.items():
                    q = b.setdefault(k, [lo, hi, 0])
                    q[0], q[1], q[2] = min(q[0], lo), max(q[1], hi), q[2] + n
            json.dump({"units": "W, L in um; C in F; M count", "all": b, "files": per}, open(f"{out}/box.json", "w"))
            print("observed box", b, flush=True)

        def run(need):
            need = sorted({k for k in need if k not in S})
            a = [(D[t][0], t, sp, i, D[t][1 if sp == "test" else 2][i]) for t, sp, i in need]
            for n, o in enumerate(pool.imap_unordered(solve, a)):
                S[(o["topology"], o["split"], o["row"])] = o
                log.write(json.dumps(o) + "\n")
                log.flush()
                if n % 200 == 0:
                    print(time.strftime("%H:%M:%S"), n, "of", len(a), flush=True)
        run([(t, "test", i) for t, i in tasks])
        T, open_ = {}, []
        for t, i in tasks:
            o = S[(t, "test", i)]
            r = {"task_id": f"T1L:{t}:test:{i:05d}", "topology": t, "stage": D[t][0], "row": i, "passed_over": []}
            r["why"] = (None if usable(o) else "no reading: " + str(o["failure"] or "an objective not read")[:80])
            if r["why"] is None:
                r["targets"] = {c: val(o["perf"], k) for c, k, _d in LINES}
                bad = table2(o["perf"])
                r["why"] = "sizing rules not all met" if o["rules_ok"] != 1.0 else ("Table 2: " + ", ".join(bad)) if bad else None
            r["admitted"] = r["why"] is None
            T[(t, i)] = r
            if r["admitted"]:
                open_.append((t, i))
        pos = {k: 0 for k in open_}
        while open_:
            run([(t, "train", order[(t, i)][pos[(t, i)]]) for t, i in open_])
            nxt = []
            for t, i in open_:
                j = order[(t, i)][pos[(t, i)]]
                o, r = S[(t, "train", j)], T[(t, i)]
                m = missed(o["perf"], r["targets"]) if usable(o) else None
                if m:
                    r.update(start_row=j, missed=m, start_values={c: val(o["perf"], k) for c, k, _d in LINES}, start_table2=table2(o["perf"]), start_rules_ok=o["rules_ok"])
                    continue
                r["passed_over"].append([j, "misses no line" if m == [] else "no reading"])
                pos[(t, i)] += 1
                if pos[(t, i)] < len(order[(t, i)]):
                    nxt.append((t, i))
                else:
                    r.update(admitted=False, why="no start misses a line")
            open_ = nxt
    with open(f"{out}/tasks.jsonl", "w") as f:
        for k in tasks:
            f.write(json.dumps(T[k]) + "\n")
    C, adm = collections.Counter, [r for r in T.values() if r["admitted"]]
    sec = [o["seconds"] for o in S.values()]
    top = {t: {"stage": D[t][0], "test_rows": len(D[t][1]), "train_rows": len(D[t][2]), "admitted": sum(r["admitted"] for r in T.values() if r["topology"] == t),
               "left_out": dict(C(r["why"].split(":")[0] for r in T.values() if r["topology"] == t and not r["admitted"])), "parameters": sum(k.startswith("param_") for k in D[t][1][0])} for t in D}
    s = {"topologies": top, "without_split": no_csv, "test_rows": len(T), "admitted": len(adm), "admitted_by_stage": dict(C(r["stage"] for r in adm)),
         "left_out": dict(C(r["why"][:100] for r in T.values() if not r["admitted"])), "missed_count": dict(sorted(C(len(r["missed"]) for r in adm).items())),
         "missed_lines": dict(C(x for r in adm for x in r["missed"])), "start_table2_missed": dict(C(x for r in adm for x in r["start_table2"])),
         "start_rules_not_met": sum(r["start_rules_ok"] != 1.0 for r in adm), "passed_over": dict(C(w for r in T.values() for _j, w in r["passed_over"])),
         "solves": len(S), "cpu_h": sum(sec) / 3600, "median_s": st.median(sec), "mean_s": st.mean(sec)}
    json.dump(s, open(f"{out}/summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "topologies"}, indent=1))


if __name__ == "__main__":
    main()
