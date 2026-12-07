"""Generation-time profile of run2 (measured) and the r3h estimate built on it (r3h item B).

  python gen_profile.py RUN2_ROLLOUTS POOL_JSONL STEP [STEP ...]

Measured, per run2 step: the decisions of every session (decision records with actor_id b1_learner and checkpoint
global_step_<step>, i.e. made in that step, not inherited from a learner prefix; wall_s =
seconds since the session's Episode was restored, dopt/episode.py:112, :324), so a session's decision completion times
are its wall_s values. Per decision j >= 1: duration = wall_s[j] - wall_s[j-1], and the number of sessions still in
flight at its start. A least-squares line duration = a + b x in-flight sessions over the measured steps is the latency
model (vLLM serves every in-flight session at once: max_num_seqs 64 x 4 replicas; beyond that requests wait).
Calibration: the model, fed run2's own per-session decision counts, against run2's measured last completion.
Estimate: the model fed r3h's start mix (64 starts: per family 8 fixed = one per target stratum + surplus spread over
the family's strata, 8 learner with >= 10 calls left) for H = 10 and for "to the end of the budget" (all 16 per family
fixed: no learner end state keeps a further 40 calls), decisions = counted calls x the measured decisions per counted
call, capped at 2 H."""
import glob
import heapq
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np

root, pool_path, steps = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]]
X, Y, per_step = [], [], {}
calls_tot = dec_tot = 0
for st in steps:
    sess = []
    for f in glob.glob(os.path.join(root, f"step{st:05d}", "*.jsonl")):
        ts, nc = [], 0
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if '"b1_learner"' not in line:
                    continue
                r = json.loads(line)
                act = r.get("actor") or {}
                # this session's own decisions only: a learner prefix carries earlier sessions' b1_learner decisions,
                # whose checkpoint is an earlier step (agent_loop.py meta "checkpoint": global_step_<step>)
                if r.get("type") != "decision" or act.get("actor_id") != "b1_learner" or act.get("checkpoint") != f"global_step_{st}":
                    continue
                ts.append(float(r["wall_s"]))
                if (r.get("outcome") or {}).get("call") is not None:
                    nc += 1
        if ts:
            sess.append(sorted(ts))
            calls_tot += nc
            dec_tot += len(ts)
    ends = sorted(s[-1] for s in sess)
    durs = []
    for s in sess:
        for j in range(1, len(s)):
            t0 = s[j - 1]
            inflight = len(ends) - int(np.searchsorted(ends, t0, side="right"))
            X.append(inflight)
            Y.append(s[j] - t0)
            durs.append(s[j] - t0)
    first = [s[0] for s in sess]
    per_step[st] = {"sessions": len(sess), "decisions": sum(len(s) for s in sess),
                    "dec_per_session": float(np.mean([len(s) for s in sess])),
                    "last_completion_s": max(ends), "first_decision_p50_p90_s": [float(np.percentile(first, q)) for q in (50, 90)],
                    "later_decision_p50_p90_s": [float(np.percentile(durs, q)) for q in (50, 90)] if durs else None,
                    "counts": [len(s) for s in sess]}
b, a = np.polyfit(np.array(X, float), np.array(Y, float), 1)
dec_per_call = dec_tot / max(1, calls_tot)
print(json.dumps({"steps": steps, "fit_duration_s": {"a": round(float(a), 1), "b_per_session": round(float(b), 3),
                  "n": len(X)}, "decisions_per_counted_call": round(dec_per_call, 3),
                  "per_step": {k: {kk: vv for kk, vv in v.items() if kk != "counts"} for k, v in per_step.items()}},
                 indent=1))


def simulate(counts, first_extra=0.0):
    """Every session starts at 0; a decision started with n sessions in flight lasts a + b n."""
    left = list(counts)
    inflight = sum(1 for c in left if c > 0)
    heap = []
    for i, c in enumerate(left):
        if c > 0:
            heapq.heappush(heap, (first_extra + a + b * inflight, i))
    t = 0.0
    while heap:
        t, i = heapq.heappop(heap)
        left[i] -= 1
        if left[i] == 0:
            inflight -= 1
        else:
            heapq.heappush(heap, (t + a + b * inflight, i))
    return t


cal = {st: (round(simulate(v["counts"]), 0), round(v["last_completion_s"], 0)) for st, v in per_step.items()}
print("calibration (model end s, measured last completion s):", cal)

E = [json.loads(l) for l in open(pool_path, encoding="utf-8") if l.strip()]
by = defaultdict(list)
for e in E:
    by[(e["family_id"], e["stratum"])].append(int(e["remaining"]))
fams = sorted({f for f, _ in by})


def starts(to_end: bool, rng: random.Random):
    out = []
    for f in fams:
        strata = sorted(s for ff, s in by if ff == f)
        n_fix = 16 if to_end else 8
        picks = strata[:n_fix] + [rng.choice(strata) for _ in range(max(0, n_fix - len(strata)))]
        for s in picks:
            out.append(rng.choice(by[(f, s)]))
        if not to_end:
            out += [rng.randint(10, 30) for _ in range(8)]    # learner: >= 10 calls left by the admission rule
    return out


rng = random.Random(0)
for name, to_end, H in (("H10", False, 10), ("to_end", True, 40)):
    res = []
    for _ in range(50):
        sessions = []
        for rem in starts(to_end, rng):
            calls = min(H, rem)
            dec = min(2 * H, int(round(calls * dec_per_call)))
            sessions += [dec] * 4
        res.append((simulate(sessions), sum(sessions)))
    t = np.array([r[0] for r in res])
    d = np.array([r[1] for r in res])
    print(name, "decisions per update mean %.0f; model gen s p50 %.0f p90 %.0f (min %.1f / %.1f)"
          % (d.mean(), np.percentile(t, 50), np.percentile(t, 90), np.percentile(t, 50) / 60, np.percentile(t, 90) / 60))
