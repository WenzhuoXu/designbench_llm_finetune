"""Prover tail per update for stage 64 cap4v (coordinator 12-09 build order item 3): replays the session-log arrival times
of run2 updates (512 sessions per update, every cell, 2-call windows = cap4v's layout) through a list scheduler with the
measured runner cost per call (T1 1.92, T2 0.35, T4 0.10, T3 0.012 s incl. restore), one unit per (session, seed), and
reports per T1 option (seeds x calls) the time after the last log lands until every unit is done, for P_gen processes during
generation and P_tail after it. Other families: 8 seeds x 20 calls."""
import glob, heapq, json, os, sys
import numpy as np

R9 = "/project/community/wxu2/dopt_b1_9b"
COST = {"T1": 4.575, "T2": 0.506, "T4": 0.16, "T3": 0.006}   # prover run 12-09 19:32 (prover_fit runner cost, under 48-process load)
steps = sorted(glob.glob(R9 + "/run2/rollouts_gpg/step*"))[-12:]
ups = []
for sd in steps:
    fs = glob.glob(sd + "/*.jsonl")
    if len(fs) < 400:
        continue
    rec = []
    for f in fs:
        with open(f) as fh:
            fam = str(json.loads(fh.readline())["family"])[:2]
        rec.append((os.path.getmtime(f), fam))
    rec.sort()
    ups.append((os.path.basename(sd), rec))
print("updates", [(s, len(r), round(r[-1][0] - r[0][0])) for s, r in ups])
for s, r in ups[:3]:
    t_end = r[-1][0]
    for fam in ("T1", "T2", "T3", "T4"):
        d = np.array([t_end - t for t, f in r if f == fam])
        print(s, fam, len(d), "landed in last 60/120/300 s:", int((d <= 60).sum()), int((d <= 120).sum()), int((d <= 300).sum()))


def tail(rec, opt, p_gen, p_tail):
    t_end = rec[-1][0]
    units = []
    for t, fam in rec:
        k, n = opt if fam == "T1" else (8, 20)
        units += [(t, n * COST[fam])] * k
    units.sort()
    free = [rec[0][0]] * p_gen + [t_end] * (p_tail - p_gen)   # extra tail processes free from generation end
    heapq.heapify(free)
    last = 0.0
    for t, d in units:
        f = heapq.heappop(free)
        s = max(f, t)
        heapq.heappush(free, s + d)
        last = max(last, s + d)
    return last - t_end, sum(d for _, d in units)


for p_gen, p_tail in ((32, 64), (32 + 48, 64 + 48), (32 + 96, 64 + 96)):
    print(f"\nP_gen {p_gen}, P_tail {p_tail}")
    for opt in ((4, 10), (4, 15), (4, 20)):
        r = [tail(rec, opt, p_gen, p_tail) for _, rec in ups]
        tl = np.array([x[0] for x in r])
        print(f"  T1 {opt[0]} x {opt[1]}: tail s mean {tl.mean():.0f} max {tl.max():.0f}; CPU-s/update {np.mean([x[1] for x in r]):.0f}")
