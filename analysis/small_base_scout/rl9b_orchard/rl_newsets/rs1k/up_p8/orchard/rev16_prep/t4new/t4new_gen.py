"""t4new_gen.py OUT FIRST LAST (WORKERS; PYTHONPATH = harness_v42): new T4 boards for stage 16 (REV16_ORDER.md, T4 board pool), CPU.

For every index in ascending order: the board generator as it stands (dopt.families.t4_thermal.make_problem, old-solver calibration,
witnesses on), then, for a board of a training group, the reading on the current solver by t4r2/r2_check.py `work` (start, the
generator's no-hardware layout search, `ordinary`).  A board of a held-out group is dropped here: only its index, group and seconds
are written.
OUT/idx/<index>.json = {"index", "group_id", "gen_s", "attempt", "heldout_group" | "record", "chk" | "error"}; an index with a file is
skipped, so a rerun resumes.
"""
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

HELD = {"T4/zone0/n5", "T4/zone0/n7", "T4/zone1/n7", "T4/zone3/n7"}
OUT, A, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])


def work(i):
    fn = f"{OUT}/idx/{i:05d}.json"
    if os.path.exists(fn):
        return i, "have"
    from dopt.families.t4_thermal import make_problem
    import r2_check
    t0 = time.time()
    o = {"index": i}
    try:
        r = make_problem(i)
        o.update(group_id=r["group_id"], attempt=r["generator"]["attempt"], start=r["generator"]["start"], gen_s=round(time.time() - t0, 1))
        r["generation_seconds"] = o["gen_s"]
        if r["group_id"] in HELD:
            o["heldout_group"] = True
        else:
            d = f"{OUT}/chk"
            r2_check.work((r, d))
            o["record"], o["chk"] = r, json.load(open(f"{d}/{r['problem_id']}.json"))
            o["read_s"] = round(time.time() - t0 - o["gen_s"], 1)
    except Exception as e:                                        # noqa: BLE001
        o.update(error=f"{type(e).__name__}: {e}", tb=traceback.format_exc(limit=4), gen_s=round(time.time() - t0, 1))
    with open(fn + ".tmp", "w") as f:
        json.dump(o, f)
    os.replace(fn + ".tmp", fn)
    return i, f"{o.get('group_id')} {'held-out group' if o.get('heldout_group') else o.get('error', 'ok')[:80]} gen {o['gen_s']} s read {o.get('read_s')} s"


if __name__ == "__main__":
    os.makedirs(OUT + "/idx", exist_ok=True)
    os.makedirs(OUT + "/chk", exist_ok=True)
    t0 = time.time()
    with Pool(int(os.environ.get("WORKERS", "8")), maxtasksperchild=8) as p:
        for i, s in p.imap_unordered(work, range(A, B + 1), chunksize=1):
            print(i, s, "t %.0f" % (time.time() - t0), flush=True)
    print("DONE", A, B, "%.0f s" % (time.time() - t0), flush=True)
