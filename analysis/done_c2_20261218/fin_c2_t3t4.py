"""Adopted T3 and T4 finishers, unchanged, on the hand-off designs of criterion 2 (final incumbents or design0).

T3: fin_t3f.work (FINISHER_T3_20261212.md, mode 'all' = all variables, the finisher of the S-form readout section 12),
    run as job j3469 ran it: cwd /storage/wxu/dopt/fin_t3, ./env/bin/python, PYTHONPATH=fin_bundle/harness.
T4: r2_fin.work = fin_t4.py mode 'hw' on the rev2 module (FINISHER_T4_20261212.md; FINISHER_NEWSETS section 1), run as
    finn/fin_leaders_t4.py runs it: cwd /storage/wxu/dopt/t4rev, ./env/bin/python.
Problem records are the line's held-out file (T3 md5 3616ee6f, T4 md5 6b967bd3), passed as PROBLEMS.jsonl.

usage: fin_c2_t3t4.py T3|T4 PROBLEMS.jsonl LEADERS.json OUT_DIR TAG     (env WORKERS)
Finishes the last leader of every entry (the design held at call B; for design0 entries the start itself).
Outputs: OUT_DIR/<problem_id>/<TAG>__<episode>.json, existing files skipped (a rerun resumes).
"""
import json, os, sys, time

fam, probf, leadf, outdir, tag = sys.argv[1:6]
recs = {}
for l in open(probf):
    r = json.loads(l)
    recs[r["problem_id"]] = r
sys.path.insert(0, ".")
if fam == "T3":
    import fin_t3f as FT

    def mk(rec, e, ld, path):
        return (rec, e["episode"], ld["design"], path, "all", {"kind": "c2_" + tag, "episode": e["episode"],
                                                                "stored_objective": ld["objective"]})
    work = FT.work
else:
    import r2_fin as RF

    def mk(rec, e, ld, path):
        return (rec, tag, e["episode"], ld["design"], path)
    work = RF.work

T = []
for e in json.load(open(leadf)):
    if not e["leaders"]:
        continue
    ld = e["leaders"][-1]
    path = os.path.join(outdir, e["problem_id"], "%s__%s.json" % (tag, e["episode"]))
    if not os.path.exists(path):
        T.append(mk(recs[e["problem_id"]], e, ld, path))
print(fam, tag, "tasks", len(T), flush=True)
if __name__ == "__main__":
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(int(os.environ.get("WORKERS", "4")), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(work, T, chunksize=1):
            if r is not None:
                print(json.dumps(r, default=str)[:400], flush=True)
    print("DONE", fam, tag, "wall_min %.1f" % ((time.time() - t0) / 60), flush=True)
