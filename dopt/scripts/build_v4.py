"""Problem set v4: a generated pool per family, then a group split.

    python -m dopt.scripts.build_v4 pool   --family T2 --start 0 --n 160 --workers 48 --out POOL.jsonl
    python -m dopt.scripts.build_v4 select --family T2 --pool POOL.jsonl [--pool ...] \
        --pilot pilot1/problems.jsonl --out v4/T2 --commit <sha>

Selection (coordinator, 12-02/03):
- heldout: 10 problems, 5 repair + 5 headroom; its groups never appear in train and exclude the
  groups of the pilot1 problems (pilot1 episodes are reused as training rows);
- train: 50 problems; repair : headroom = 1 : 1 for T1, 3 : 1 for T2-T4 (38 + 12); if the repair
  pool runs out the rest is headroom;
- within each start class, round-robin over sub-types (T1 amp / ldo; T3 bridge / cantilever /
  tower), then over groups (fewest picked first, ties in sha256(group_id) order), then problems in
  sha256(problem_id) order; when the pool has fewer than 40 groups (T1, T3, T4) heldout instead
  fills groups it has already opened first (at most 3 problems per group; 4 for T1, so the heldout
  LDOs fit one of its three usable LDO groups), so train keeps most groups;
- every problem has both witnesses feasible and better strictly better than ordinary.
Outputs <out>/train.jsonl, <out>/heldout.jsonl and <out>/READY (counts, group lists per split,
commit). Records get split = "train" / "heldout_problem"; prior_evals stay empty.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")

TRAIN_MIX = {"T1": (25, 25), "T2": (38, 12), "T3": (38, 12), "T4": (38, 12)}
HELDOUT_MIX = (5, 5)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def start_of(r):
    return r.get("start") or (r.get("generator") or {}).get("start")


def subtype(fam, r):
    if fam == "T1":
        return "ldo" if "ldo" in r["group_id"].lower() else "amp"
    if fam == "T3":
        return str((r.get("spec") or {}).get("family"))
    return "all"


def witnesses_ok(r):
    w = r.get("witnesses_private") or {}
    o, b = w.get("ordinary"), w.get("better")
    if not (o and b and o.get("feasible") and b.get("feasible")):
        return False
    if o.get("objective") is None or b.get("objective") is None:
        return False
    if r["objective"]["direction"] == "min":
        return b["objective"] < o["objective"]
    return b["objective"] > o["objective"]


def _gen(args):
    fam, i, start = args
    from dopt.families import make_problem
    t0 = time.perf_counter()
    try:
        rec = make_problem(fam, i, **({"start": start} if start else {}))
        return i, rec, None, time.perf_counter() - t0
    except Exception as e:
        return i, None, "%s: %s\n%s" % (type(e).__name__, e, traceback.format_exc(limit=4)), time.perf_counter() - t0


def cmd_pool(a):
    if a.indices:
        # "i:kind" forces the start kind of index i (T1), plain "i" keeps the generator's rule
        jobs = []
        for tok in a.indices.split(","):
            i, _, kind = tok.partition(":")
            jobs.append((a.family, int(i), kind or None))
    else:
        jobs = [(a.family, i, None) for i in range(a.start, a.start + a.n)]
    n_ok = 0
    with open(a.out, "w") as fo, Pool(a.workers) as pool:
        for i, rec, err, secs in pool.imap_unordered(_gen, jobs, chunksize=1):
            if rec is None:
                print("index %d failed (%.0f s): %s" % (i, secs, err.splitlines()[0]), flush=True)
                continue
            rec["generation_seconds"] = secs
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            n_ok += 1
            print("index %d ok %s %s %.0f s" % (i, rec["group_id"], start_of(rec), secs), flush=True)
    print("pool %s: %d of %d" % (a.out, n_ok, len(jobs)))


HELDOUT_PACK_BELOW = 40     # pool groups; fewer -> heldout packs into few groups
HELDOUT_GROUP_CAP = 3


def pick(fam, pool, quotas, allowed, taken_ids, pack=False, cap=None):
    """Round-robin within each start class over sub-types, then groups: fewest picked first
    (spread), or with pack=True groups already opened first (at most `cap` problems each), so
    a family with few groups keeps most of them for train."""
    chosen = []
    per_group = collections.Counter()
    types = sorted({subtype(fam, r) for r in pool})
    deficit = 0
    for start, n in (("repair", quotas[0]), ("headroom", quotas[1])):
        n += deficit if start == "headroom" else 0
        k, misses, got = 0, 0, 0
        while got < n and misses < len(types):
            t = types[k % len(types)]
            k += 1
            cand = [r for r in pool if subtype(fam, r) == t and start_of(r) == start
                    and allowed(r["group_id"]) and r["problem_id"] not in taken_ids
                    and (cap is None or per_group[r["group_id"]] < cap)]
            if not cand:
                misses += 1
                continue
            misses = 0
            if pack:
                cand.sort(key=lambda r: (0 if per_group[r["group_id"]] else 1, sha(r["group_id"]),
                                         sha(r["problem_id"])))
            else:
                cand.sort(key=lambda r: (per_group[r["group_id"]], sha(r["group_id"]), sha(r["problem_id"])))
            r = cand[0]
            chosen.append(r)
            taken_ids.add(r["problem_id"])
            per_group[r["group_id"]] += 1
            got += 1
        if start == "repair":
            deficit = n - got           # fall back to headroom only when repair runs out
    return chosen


def cmd_select(a):
    fam = a.family
    pool, seen = [], set()
    for p in a.pool:
        for line in open(p):
            r = json.loads(line)
            if r["problem_id"] in seen:
                continue
            seen.add(r["problem_id"])
            pool.append(r)
    n_pool = len(pool)
    pool = [r for r in pool if witnesses_ok(r) and start_of(r) in ("repair", "headroom")]
    pilot_groups, pilot_ids = set(), []
    for line in open(a.pilot):
        r = json.loads(line)
        if r["problem_id"].startswith(fam + "_"):
            pilot_ids.append(r["problem_id"])
            g = r["group_id"]
            if fam == "T2":            # v4 T2 groups by start section
                g = "T2/naca4/" + (r.get("source") or {}).get("row_id", "")
            pilot_groups.add(g)
    taken = set()
    n_groups = len({r["group_id"] for r in pool})
    pack = n_groups < HELDOUT_PACK_BELOW
    cap = a.heldout_cap if pack else None
    excluded = set() if a.allow_pilot_groups else pilot_groups
    held = pick(fam, pool, HELDOUT_MIX, lambda g: g not in excluded, taken, pack=pack, cap=cap)
    held_groups = {r["group_id"] for r in held}
    train = pick(fam, pool, TRAIN_MIX[fam], lambda g: g not in held_groups, taken)
    os.makedirs(a.out, exist_ok=True)
    for name, rows, split in (("train", train, "train"), ("heldout", held, "heldout_problem")):
        with open(os.path.join(a.out, name + ".jsonl"), "w") as fo:
            for r in rows:
                r = dict(r)
                r["split"] = split
                r["prior_evals"] = []
                r["set"] = "v4"
                fo.write(json.dumps(r) + "\n")

    def counts(rows):
        c = collections.Counter("%s/%s" % (start_of(r), subtype(fam, r)) for r in rows)
        return dict(sorted(c.items()))

    ready = {
        "family": fam, "set": "v4", "commit": a.commit,
        "files": {"train": os.path.join(a.out, "train.jsonl"), "heldout": os.path.join(a.out, "heldout.jsonl")},
        "counts": {"train": len(train), "heldout": len(held)},
        "start_subtype_counts": {"train": counts(train), "heldout": counts(held)},
        "groups": {"train": sorted({r["group_id"] for r in train}), "heldout": sorted(held_groups)},
        "pilot1_groups_excluded_from_heldout": sorted(excluded),
        "pilot1_groups": sorted(pilot_groups),
        "pilot1_rule": ("dropped (coordinator 12-03: pilot1 rows are excluded from training)"
                        if a.allow_pilot_groups else "heldout excludes pilot1 groups"),
        "pilot1_problem_ids": pilot_ids,
        "pool": {"generated": n_pool, "eligible": len(pool), "groups": n_groups, "files": a.pool},
        "heldout_group_mode": ("pack (pool has %d groups < %d; at most %d problems per heldout group)"
                               % (n_groups, HELDOUT_PACK_BELOW, cap) if pack else
                               "spread (pool has %d groups)" % n_groups),
        "rule": __doc__.split("Selection")[1].split("Outputs")[0].strip(),
    }
    assert not (set(ready["groups"]["train"]) & held_groups)
    assert not (held_groups & excluded)
    with open(os.path.join(a.out, "READY"), "w") as fh:
        json.dump(ready, fh, indent=1)
    print(json.dumps({k: ready[k] for k in ("counts", "start_subtype_counts")}, indent=1))
    print("groups train %d heldout %d" % (len(ready["groups"]["train"]), len(held_groups)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool")
    p.add_argument("--family", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--indices", default="", help="comma list of i or i:repair / i:headroom")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    s = sub.add_parser("select")
    s.add_argument("--family", required=True)
    s.add_argument("--pool", action="append", required=True)
    s.add_argument("--pilot", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--commit", default="")
    s.add_argument("--allow-pilot-groups", action="store_true",
                   help="heldout may use pilot1 groups (coordinator 12-03; used for T3)")
    s.add_argument("--heldout-cap", type=int, default=HELDOUT_GROUP_CAP,
                   help="max problems per heldout group in pack mode (T1: 4, so heldout LDOs fit one group)")
    a = ap.parse_args()
    (cmd_pool if a.cmd == "pool" else cmd_select)(a)


if __name__ == "__main__":
    main()
