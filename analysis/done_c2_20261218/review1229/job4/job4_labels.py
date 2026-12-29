"""Job 4: `better` labels for the 9 boards of the 24 that were admitted at stage 6 without one, by the v4.2 label rule
(t4r2/labels/v42_labels.py): the lowest-cost design that is written in the design format and feasible on rev2 at the
family's mesh, among every stored design of the board read on rev2 and the format write-out of the hw finish of each
feasible one; a label exists only below `ordinary`.
Stored designs of these boards: the pool_pkb1 reading episodes (2 model episodes + pool_initial per board, Orchard
pool_pkb1/episodes/s2), the record's start design0 and `ordinary` witness, and the Job 4 episodes of the lines given.
Run from /storage/wxu/dopt/t4rev with env/bin/python, PYTHONPATH=harness:../fin_t4 (r2_solve.work / r2_fin.work unchanged).
usage: python job4_labels.py RECORDS.jsonl OUT_DIR collect|solve|fin|label  GROUP=GLOB ...   (env WORKERS)
  stores: OUT_DIR/r2_solve/<pid>/<key>.json, OUT_DIR/r2_fin/<pid>/<key>.json, OUT_DIR/designs.json (key -> groups),
          OUT_DIR/labels.json, OUT_DIR/labels_table.json
"""
import glob, hashlib, json, os, re, sys, time

recf, out, mode = sys.argv[1:4]
recs = {json.loads(l)["problem_id"]: json.loads(l) for l in open(recf) if l.strip()}
NINE = ["T4_board_%s" % b for b in "0013 0021 0011 0019 0003 0007 0009 0083 0107".split()]
cj = lambda o: json.dumps(o, sort_keys=True, separators=(",", ":"))
key_of = lambda d: hashlib.sha1(cj(d).encode()).hexdigest()[:20]
ok = lambda s: bool(s) and bool(s.get("feasible")) and not s.get("failure")


def is_fmt(d):
    r = lambda v, n: abs(round(float(v), n) - float(v)) < 1e-12
    return all(r(c[0], 2) and r(c[1], 2) for c in d["components"].values()) and all(r(s[0], 2) and r(s[1], 2) for s in d["sinks"].values()) \
        and all(v is None or r(v[1], 3) for v in d["spreader"].values()) and all(r(v, 2) for v in d["k"].values())


def collect(specs):
    D = {}   # pid -> key -> {"design", "groups"}

    def add(pid, g, d):
        e = D.setdefault(pid, {}).setdefault(key_of(d), {"design": d, "groups": []})
        if g not in e["groups"]:
            e["groups"].append(g)
    for pid in NINE:
        add(pid, "design0", recs[pid]["design0"])
        add(pid, "ordinary", recs[pid]["witnesses_private"]["ordinary"]["design"])
    for spec in specs:
        g, pat = spec.split("=", 1)
        n = 0
        for fn in sorted(glob.glob(pat)):
            pid = re.match(r"(T4_board_\d+)__", os.path.basename(fn)).group(1)
            if pid not in NINE:
                continue
            n += 1
            for ln in open(fn):
                if ln.strip():
                    nd = json.loads(ln).get("node")
                    if nd and "design" in nd:
                        add(pid, g, nd["design"])
        print("group", g, "files", n, flush=True)
    old = json.load(open(os.path.join(out, "designs.json"))) if os.path.exists(os.path.join(out, "designs.json")) else {}
    for pid, ks in old.items():      # a later collect only adds
        for k, v in ks.items():
            for g in v["groups"]:
                add(pid, g, v["design"])
    json.dump(D, open(os.path.join(out, "designs.json"), "w"))
    print({pid: len(v) for pid, v in D.items()})


def tasks(sub):
    D = json.load(open(os.path.join(out, "designs.json")))
    return [(recs[pid], v["groups"][0], k, v["design"], os.path.join(out, sub, pid, "%s.json" % k)) for pid in NINE for k, v in D[pid].items()]


os.makedirs(out, exist_ok=True)
if mode == "collect":
    collect(sys.argv[4:])
elif mode in ("solve", "fin"):
    from multiprocessing import Pool
    if mode == "solve":
        import r2_solve as S
        work, T = S.work, tasks("r2_solve")
    else:
        import r2_fin as RF
        work = RF.work
        T = [t for t in tasks("r2_fin") if ok(json.load(open(t[4].replace(os.sep + "r2_fin" + os.sep, os.sep + "r2_solve" + os.sep)))["r2"])]
    T = [t for t in T if not os.path.exists(t[4])]
    print(mode, "tasks", len(T), flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get("WORKERS", "8")), maxtasksperchild=(None if mode == "solve" else 1)) as pool:
        for n, r in enumerate(pool.imap_unordered(work, T, chunksize=1), 1):
            if n % 100 == 0 or (isinstance(r, dict) and r.get("error")):
                print(n, len(T), json.dumps(r), flush=True)
    print("DONE", mode, "wall_min %.1f" % ((time.time() - t0) / 60), flush=True)
else:
    D = json.load(open(os.path.join(out, "designs.json")))
    labels, table = {}, {}
    for pid in NINE:
        o_new = recs[pid]["witnesses_private"]["ordinary"]["objective"]
        cands, n_solved, n_feas, n_fin = [], 0, 0, 0
        for k, v in D[pid].items():
            fs = os.path.join(out, "r2_solve", pid, k + ".json")
            if not os.path.exists(fs):
                continue
            n_solved += 1
            s = json.load(open(fs))
            if s.get("invalid") or not ok(s["r2"]):
                continue
            n_feas += 1
            if is_fmt(v["design"]):
                cands.append((float(s["r2"]["objective"]), "stored design", k, v["groups"], v["design"]))
            ff = os.path.join(out, "r2_fin", pid, k + ".json")
            if os.path.exists(ff):
                f = json.load(open(ff))
                if f.get("end_design_format") is not None and ok(f.get("end_format_r2")) and is_fmt(f["end_design_format"]):
                    n_fin += 1
                    cands.append((float(f["end_format_r2"]["objective"]), "hw finish (format write-out)", k, v["groups"], f["end_design_format"]))
        cands.sort(key=lambda c: c[0])
        pool_only = [c for c in cands if any(g in ("pool", "design0", "ordinary") for g in c[3])]
        row = {"ordinary": o_new, "designs": len(D[pid]), "solved": n_solved, "feasible": n_feas, "finish_writeouts_feasible": n_fin,
               "groups": sorted({g for v in D[pid].values() for g in v["groups"]}),
               "better_pool_only": pool_only[0][0] if pool_only and pool_only[0][0] < o_new else None}
        if cands and cands[0][0] < o_new:
            b = cands[0]
            labels[pid] = {"objective": b[0], "design": b[4], "source": "%s of %s (groups %s)" % (b[1], b[2], ",".join(b[3]))}
            row.update(better=b[0], source=labels[pid]["source"],
                       best_by_group={g: min(c[0] for c in cands if g in c[3]) for g in row["groups"] if any(g in c[3] for c in cands)})
        else:
            row.update(better=None, source=None)
        table[pid] = row
        print(pid, "ordinary %.4g better %s (%s) pool-only %s feasible %d/%d fin %d" % (
            o_new, row["better"], row["source"], row["better_pool_only"], n_feas, n_solved, n_fin))
    json.dump(labels, open(os.path.join(out, "labels.json"), "w"))
    json.dump(table, open(os.path.join(out, "labels_table.json"), "w"), indent=1)
