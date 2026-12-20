"""pkb1 start-state pool: stored pools plus the drc collection of merged_rs1k3g26, every improve entry with its draw class.

Scope: method and data only.

Specification: STAGE6_GEMINI.md 2.1 (sources, 88 T4 boards, #post / #feas), PATH.md block "Stage 6 (pkb1), settled 12-17
00:30" amendments (1) and (2). No episode is run and no solver is called here: entries and their compact logs are taken as
built (each source pool was replay-verified by its own build, dopt_rl/pool.py build()), and the class of an improve entry
is read off the state restored exactly as the harness worker restores it (Episode.from_log, resolve False, branch True)
by the function the learner store uses online (dopt_rl/pkval.py end_class).

  PYTHONPATH=<harness_rs1>:<impl_pkb1> DOPT_T4D1_KIT=<kit> python make_pool_pkb1.py --out POOL_DIR \
      --src DIR:FAM/PHASE[,FAM/PHASE...] [--src ...] [--drop-problem ID ...] [--workers N]

  --src     a pool directory (pool.jsonl + episodes/) and the family / phase cells taken from it, in order; a prefix id
            already taken from an earlier source is skipped and counted (the initial state of a problem appears in
            several pools with one id). Of record (98j's prep):
              pool_t4d1     T4/improve, T4/repair     (48 v4.2 boards, rev2 solver; sheets / bare / post entries)
              pool_imp1c    T1pub/improve, T1pub/repair, T3/repair
              pool_new      T4/improve, T4/repair, T3/improve, T1pub/improve, T1pub/repair
                            = dopt_rl.pool build on the drc episodes of merged_rs1k3g26 (collect_pkb1.sh) over the 40
                            admitted boards (data/T4_new40_train.jsonl, build_t4new.py), the 48 v4.2 boards, the 50 T3
                            train frames and the 9 T1pub circuits (their initial states included)
  --drop-problem  problem ids left out (T4_board_0048, T4_board_0070: plan A8).
Draw class (field `cls`) of an improve entry: T4 sheets / bare / post (t4val.end_class); T3 and T1pub feas / post
(pkval.end_class). An improve entry whose class is None (infeasible inside its parent's structure; diverged) is left out
and counted. Repair entries carry no class.
pool_report.json: entries per cell#cls x source, problems per cell, dropped counts, and per family
  share_post = 'post' / improve decision states of the stored-episode entries (source 'base'; left-out states
               counted in the denominator), the rule of impl_t4d1's make_pool_t4d1.py, as quotas_pkb1.py reads it;
  post_entries = #post entries of the family.
Exit 0 done; 2 inputs; 3 a rule failed.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def die(rc, msg):
    print(msg, file=sys.stderr)
    sys.exit(rc)


def sha1_of(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def classify(job):
    """(log path, family id, uptos) -> {upto: (phase, cls, why)}."""
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.replay import read_log
    from dopt_rl import pkval
    log_path, fam, family, uptos = job
    recs = [dict(r) for r in read_log(log_path)[0]]
    env = make_env(family)
    out, loaded = {}, False
    for u in sorted(set(uptos)):
        ep, mism = Episode.from_log(recs, env, upto=int(u), resolve=False, branch=True, actor={"kind": "pool"},
                                    method="b1")
        if not loaded:
            env.load = lambda _p: None          # the same problem for every prefix of this log
            loaded = True
        if mism:
            out[u] = ("mismatch", None, str(mism[:1])[:200])
            continue
        if ep.incumbent() is None:
            out[u] = ("repair", None, None)
            continue
        cls = pkval.end_class(ep, fam)
        why = None
        if cls is None:
            cur = ep.nodes[ep.current]
            why = "diverged" if cur.result.failure else "infeasible inside its parent's structure"
        out[u] = ("improve", cls, why)
    return log_path, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--drop-problem", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    tmp = a.out.rstrip("/") + ".tmp"
    if os.path.exists(a.out):
        die(2, f"{a.out} exists")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "episodes"))
    drop = set(a.drop_problem)
    entries, seen, counts = [], set(), defaultdict(int)
    sources = []
    for si, spec in enumerate(a.src):
        d, _, cells = spec.partition(":")
        want = {c.strip() for c in cells.split(",") if c.strip()}
        pj = os.path.join(d, "pool.jsonl")
        if not os.path.exists(pj) or not want:
            die(2, f"bad --src {spec}")
        n_in = 0
        for line in open(pj, encoding="utf-8"):
            e = json.loads(line)
            if f"{e['family_id']}/{e['phase']}" not in want:
                continue
            if e["problem_id"] in drop:
                counts["dropped_problem"] += 1
                continue
            if e["prefix_id"] in seen:
                counts[f"duplicate_id <- {os.path.basename(d.rstrip('/'))}"] += 1
                continue
            seen.add(e["prefix_id"])
            src_log = os.path.join(d, e["log"])
            rel = os.path.join("episodes", f"s{si}", os.path.basename(src_log))
            dst = os.path.join(tmp, rel)
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src_log, dst)
            e = dict(e, log=rel.replace(os.sep, "/"), pool_source=os.path.basename(d.rstrip("/")))
            e.pop("cls", None)                  # recomputed below for every improve entry
            entries.append(e)
            n_in += 1
        sources.append({"dir": d, "cells": sorted(want), "pool_sha1": sha1_of(pj), "entries": n_in})
    # classes of the improve entries, one job per episode log
    jobs = defaultdict(list)
    fam_of = {}
    for e in entries:
        p = os.path.join(tmp, e["log"])
        jobs[p].append(int(e["upto"]))
        fam_of[p] = (e["family_id"], e["family"])
    res = {}
    with ProcessPoolExecutor(max(1, a.workers)) as ex:
        for p, out in ex.map(classify, [(p, fam_of[p][0], fam_of[p][1], u) for p, u in sorted(jobs.items())]):
            res[p] = out
    kept, left = [], defaultdict(int)
    share = defaultdict(lambda: [0, 0])
    for e in entries:
        phase, cls, why = res[os.path.join(tmp, e["log"])][int(e["upto"])]
        if phase == "mismatch":
            left[f"{e['family_id']}: restore mismatch"] += 1
            continue
        if phase != e["phase"]:
            die(3, f"{e['prefix_id']}: stored phase {e['phase']}, restored {phase}")
        if phase == "improve" and e["source"] == "base":
            share[e["family_id"]][1] += 1
            share[e["family_id"]][0] += int(cls == "post")
        if phase == "improve":
            if cls is None:
                left[f"{e['family_id']}|improve: {why}"] += 1
                continue
            e["cls"] = cls
        kept.append(e)
    kept.sort(key=lambda e: (e["family_id"], e["problem_id"], e["source"], e["upto"], e["prefix_id"]))
    with open(os.path.join(tmp, "pool.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for e in kept:
            f.write(json.dumps(e) + "\n")
    by = defaultdict(lambda: defaultdict(int))
    probs = defaultdict(set)
    for e in kept:
        k = f"{e['family_id']}|{e['phase']}" + (f"#{e['cls']}" if e.get("cls") else "")
        by[k][e["source"]] += 1
        probs[f"{e['family_id']}|{e['phase']}"].add(e["problem_id"])
    sha = sha1_of(os.path.join(tmp, "pool.jsonl"))
    report = {"n_prefixes": len(kept), "by_cell": {k: dict(sorted(v.items()), total=sum(v.values())) for k, v in sorted(by.items())},
              "problems": {k: len(v) for k, v in sorted(probs.items())},
              "share_post": {f: (v[0] / v[1] if v[1] else 0.0) for f, v in sorted(share.items())},
              "share_post_counts": {f: v for f, v in sorted(share.items())},
              "post_entries": {f: sum(n for k, d in by.items() if k.startswith(f + "|improve#post") for n in d.values())
                               for f in sorted({e["family_id"] for e in kept})},
              "left_out": dict(sorted(left.items())), "skipped": dict(sorted(counts.items())), "sources": sources,
              "pool_sha1": sha}
    with open(os.path.join(tmp, "pool_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(tmp, "pool.sha1"), "w", encoding="utf-8") as f:
        f.write(sha + "\n")
    os.rename(tmp, a.out)
    print(json.dumps({k: report[k] for k in ("n_prefixes", "by_cell", "problems", "share_post", "left_out", "skipped")}))


if __name__ == "__main__":
    main()
