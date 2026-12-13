"""Label runs for the T2pub family: DE and CMA-ES at library defaults (t2_search.py v3, the T2 published-problem
search: DE best1bin popsize 1, mutation (0.5, 1), CR 0.7, Latin-hypercube init with the start; CMA-ES IPOP,
pop0 = 4 + 3 ln D, sigma 0.18), 2,500*D = 17,500 calls per run, start NACA 0012, on the reading of record
(t2pub_rec.solve). No local finish (FINISH=0). Resumes an interrupted run from its call log (replay).

usage: python label_launch.py OUT_DIR PART   (PART = A, B or C; each part owns a disjoint task list)
Task order: held-out instances first (seeds 0-2, both algorithms), then train (seed 0), then further seeds
(held-out 3-4, train 1) that run only as cores free up."""
import json, os, sys, time
os.environ.setdefault("FINISH", "0")
from multiprocessing import Pool
import t2pubfam_search as S
import t2pub_rec as T
from dopt.families.t2pub_airfoil import env as M

HELD = [k for k in range(M.N_INSTANCES) if M.split_of(k) == "heldout"]
TRAIN = [k for k in range(M.N_INSTANCES) if M.split_of(k) == "train"]
ALG = ("cma", "de")


def tasks_all():
    w1 = [(k, a, i) for i in (0, 1, 2) for k in HELD for a in ALG]            # 60
    w1 += [(k, a, 0) for k in TRAIN for a in ALG]                             # 100
    w2 = [(k, a, i) for i in (3, 4) for k in HELD for a in ALG]               # 40
    w2 += [(k, a, 1) for k in TRAIN for a in ALG]                             # 100
    return w1, w2


def part(name):
    w1, w2 = tasks_all()
    # wave 1 over 160 cores: A 64, B 64, C 32; wave 2 split in the same proportions
    cut1 = {"A": (0, 64), "B": (64, 128), "C": (128, 160)}[name]
    n2 = len(w2)
    cut2 = {"A": (0, n2 * 2 // 5), "B": (n2 * 2 // 5, n2 * 4 // 5), "C": (n2 * 4 // 5, n2)}[name]
    return w1[cut1[0]:cut1[1]] + w2[cut2[0]:cut2[1]]


if __name__ == "__main__":
    out_dir, name = sys.argv[1], sys.argv[2]
    P = T.problems()
    v0 = [float(q) for q in M.V0]
    tl = [("T2pub_%02d" % k, "naca0012", v0, a, i, out_dir) for (k, a, i) in part(name)]
    print("part", name, "tasks", len(tl), "budget", S.EPD * 7, flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get("WORKERS", "64")), maxtasksperchild=1) as pool:
        for j, r in enumerate(pool.imap(S.run, tl, chunksize=1)):
            print(j + 1, len(tl), json.dumps(r), flush=True)
    print("DONE wall_h", round((time.time() - t0) / 3600, 2), flush=True)
