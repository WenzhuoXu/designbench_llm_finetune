"""Rebuild run2's adv_scale.json as it stood after update N (run2k starts from global_step_N).

run2/adv_scale.json holds only the current S (EMA beta 0.2 over updates 1..latest). AdvScale.update (impl_r2 adv.py:246-259)
folds each update's per-cell ranges into S once per step; trainer.py:307-317 logs exactly those ranges as
dopt/adv_range/<cell> in the step's metrics line of logs/train_gpg.log. Replaying the EMA from the run2 seed
(impl_r2/configs/adv_scale_seed_9b_u1.json, which 51 copied to run2/adv_scale.json on the first start) over the logged
ranges gives S after any update. Two checks:
  1. the replay over every logged update reproduces run2/adv_scale.json's current S and steps;
  2. scale_divisors(S after N) equals the dopt/adv_div/<cell> logged at update N+1 (the divisors N+1 used).

usage: python replay_adv_scale.py TRAIN_LOG SEED_JSON CURRENT_JSON OUT_JSON N IMPL_DIR
"""
import json
import os
import re
import sys

log_path, seed_path, cur_path, out_path, n_str, impl = sys.argv[1:7]
N = int(n_str)
sys.path.insert(0, impl)
from dopt_rl.adv import scale_divisors  # noqa: E402

pat_step = re.compile(r"\bstep:(\d+) - ")
pat_kv = re.compile(r"dopt/(adv_range|adv_div)/([^:\s]+):([-+0-9.eE]+)")


def read_both():
    ranges, divs = {}, {}
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pat_step.search(line)
            if not m or "dopt/adv_" not in line:
                continue
            s = int(m.group(1))
            if s in ranges:      # a cached-rollout replay of the same step is not folded twice (adv.py:249)
                continue
            r, d = {}, {}
            for kind, cell, v in pat_kv.findall(line):
                (r if kind == "adv_range" else d)[cell] = float(v)
            ranges[s], divs[s] = r, d
    return ranges, divs, json.load(open(cur_path, encoding="utf-8"))


# While run2 runs, adv_scale.json folds update k's ranges when k's advantages are computed (~12 min into the update),
# but update k's metrics line is written at its end: for most of an update the file is one update ahead of the log.
# Wait (up to 90 min, every 30 s) for a moment when both hold the same updates; a stopped run2 matches at once.
import time  # noqa: E402

t0 = time.time()
check1 = True
while True:
    ranges, divs, cur = read_both()
    steps = sorted(ranges)
    if steps == [int(x) for x in cur["steps"]]:
        break
    ahead = [int(x) for x in cur["steps"]] == steps + [steps[-1] + 1]
    if ahead and os.path.exists(os.path.join(os.path.dirname(cur_path), "DONE")):
        check1 = False           # run2 stopped inside an update: its last update is folded but never logged
        break
    if time.time() - t0 > 5400:
        raise SystemExit(f"logged updates {steps[-3:]} never matched adv_scale.json steps {cur['steps'][-3:]} in 90 min")
    time.sleep(30)
print(f"log at update {steps[-1]}, adv_scale.json at update {cur['steps'][-1]} (waited {time.time() - t0:.0f} s)")
seed = json.load(open(seed_path, encoding="utf-8"))
assert steps == list(range(1, len(steps) + 1)), f"logged updates not contiguous from 1: {steps}"
b = float(seed.get("beta", 0.2))


def replay(upto):
    S = dict(seed["S"])
    for s in range(1, upto + 1):
        for k, v in ranges[s].items():
            S[k] = v if k not in S else (1.0 - b) * S[k] + b * v
    return S


S_all = replay(steps[-1])
if check1:
    d1 = max(abs(S_all[k] - float(cur["S"][k])) for k in set(S_all) | set(cur["S"]))
    print(f"check 1: replay over updates 1..{steps[-1]} vs current adv_scale.json: max |dS| = {d1:.3e}")
    assert set(S_all) == set(cur["S"]) and d1 < 1e-9, "replay does not reproduce the current S"
else:
    d1 = float("nan")
    print(f"check 1 not possible: run2 stopped after folding update {cur['steps'][-1]} without logging it; check 2 only")

S_N = replay(N)
# Update k used S after k-1, except the first update after a resume (run LOG.txt "resume from step k-1") when the stop
# came after k's advantages were folded: the resumed run replays k (cached rollout) and divides by S after k
# (KL_PREP.md: "the adv_scale state may run one update ahead"; run2: USR1 at 14:45 inside update 29, resumed from 28).
run_log = os.path.join(os.path.dirname(cur_path), "LOG.txt")
resumed = {int(x) + 1 for x in re.findall(r"resume from step (\d+)", open(run_log, encoding="utf-8").read())} \
    if os.path.exists(run_log) else set()
d2_all, ahead_used = [], []
for k in range(1, steps[-1] + 1):
    if not divs.get(k):
        continue
    dv0, dv1 = scale_divisors(replay(k - 1)), scale_divisors(replay(k))
    assert set(dv0) == set(divs[k]), f"cells of update {k}'s divisors differ"
    e0 = max(abs(float(dv0[c]) - divs[k][c]) for c in divs[k])
    e1 = max(abs(float(dv1.get(c, float("nan"))) - divs[k][c]) for c in divs[k])
    if e0 >= 1e-9 and e1 < 1e-9 and k in resumed:
        ahead_used.append(k)
        e0 = e1
    d2_all.append((e0, k))
d2, worst = max(d2_all)
print(f"check 2: scale_divisors(replayed S) vs dopt/adv_div logged at updates 1..{steps[-1]} "
      f"({len(d2_all)} updates): max diff = {d2:.3e} (update {worst}); updates replayed after a resume that divided by "
      f"S after themselves: {ahead_used or 'none'}")
assert d2 < 1e-9, "divisors of the replayed S differ from those an update used"
out = {"S": S_N, "steps": list(range(1, N + 1)), "beta": b, "gain": float(cur.get("gain", seed.get("gain", 1.0))),
       "seeded_from": cur.get("seeded_from", seed.get("seeded_from")),
       "rebuilt": (f"run2k (coordinator 12-07 23:04): run2's S after update {N}, replayed from "
                   f"{seed_path} over dopt/adv_range/* of updates 1..{N} in {log_path} "
                   f"(replay to {steps[-1]} = run2/adv_scale.json, max |dS| {d1:.1e}; divisors = those logged at "
                   f"updates 1..{steps[-1]}, max diff {d2:.1e}; resumed updates that ran one ahead: {ahead_used})")}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("S after update", N, json.dumps({k: round(v, 6) for k, v in S_N.items()}))
