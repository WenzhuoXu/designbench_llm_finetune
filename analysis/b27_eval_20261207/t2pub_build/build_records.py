"""T2pub problem records (60 instances: 50 train, 10 held-out) with design0, reading0 and the ordinary witness.
The better witness is added by write_labels.py when the label runs end. usage: python build_records.py OUT_DIR"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "repo"))
from multiprocessing import Pool
from dopt.families.t2pub_airfoil import env as M


def one(k):
    t = time.time()
    rec = M.make_problem(k)
    rec["record_wall_s"] = round(time.time() - t, 2)
    return rec


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    with Pool(16) as pool:
        recs = pool.map(one, range(M.N_INSTANCES), chunksize=1)
    for split in ("train", "heldout"):
        with open(os.path.join(out, split + ".jsonl.tmp"), "w") as fh:
            for r in recs:
                if r["split"] == split:
                    fh.write(json.dumps(r) + "\n")
        os.replace(os.path.join(out, split + ".jsonl.tmp"), os.path.join(out, split + ".jsonl"))
    for r in recs:
        o = r["witnesses_private"].get("ordinary") or {}
        print(r["problem_id"], r["split"], r["spec"]["Re"], "design0", r["reading0"]["result"]["objective"],
              r["reading0"]["result"]["feasible"], "ordinary", o.get("objective"), (o.get("construction") or "")[-40:])
