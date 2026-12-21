"""rs1 start-state pool: one pool directory for dopt_rl.pool.DoptPrefixDataset, assembled from prefix pools that already
exist on Orchard. No episode is run, no solver is called and no prefix is rebuilt: entries and their compact episode logs
are taken as built (each source pool was replay-verified by its own build, dopt_rl/pool.py build()).

Scope: method and data only.

  python make_pool_rs1.py --out POOL_DIR \
      --src DIR:FAM[,FAM...] [--src ...] \
      --train FAM=TRAIN_JSONL[:MD5PREFIX] [--train ...] \
      [--asis FAM ...] [--phase FAM=repair|improve ...] [--no-problem ID ...] [--expect FAM=N_PROBLEMS ...]

  --src     a source pool directory (pool.jsonl + episodes/) and the family ids taken from it; entries of other
            families are left behind. The sources of record:
              lab27/t1c/pool2      T1pub   706 prefixes, 9 train circuits, 18 episodes + 9 initial states (drc build on
                                           train file 09e6aa46; the pool the T1pub collection ran on)
              lab27/r5work/pool    T4, T2pub   8,049 prefixes: v4.2 T4 boards (rev2 solver) and T2pub, the step-4 model's
                                           seed-1/2 episodes on the 50 + 50 train problems + 100 initial states
              pool_r3h_9b          T3      cap1's pool (sha1 f3c8d4d2), T3 unchanged
  --train   the family's train problem file. An entry is kept only when its problem id is a split-'train' record of that
            file AND the header of its episode log names the same problem with split 'train' (the log's own problem
            record is what the harness worker restores, dopt_rl/harness_worker.py op_open). With :MD5PREFIX the file's
            md5 must start with it.
  --asis    FAM: the family's entries are taken from the pool of record as they are (T3 of pool_r3h_9b, cap1's pool:
            the 50 v4 train problems' episodes and initial states plus the r3 add-on train problems' initial states,
            whose file train_r3add.jsonl is on trace). No --train file; an entry is kept when the header of its episode
            log names its problem with split 'train'; s_P stays the stored value (that pool's own objective_scale).
  --phase   FAM=repair: only the family's entries of that phase (the phase of the held state at the prefix) enter the
            pool; the others are counted in pool_report.json decision_states and left out. rs1: every family repair.
  --no-problem   problem ids that must not occur in the output (T4_board_0008: no rev2 record); exit 3 if one does.
  --expect  FAM=N: the family's entries must span exactly N train problems; exit 3 otherwise.

s_P (the improve reward's scale; reward.py call_reward) is the RL build's own rule for every entry, never a witness:
dopt_rl.reward.objective_scale(problem record, family unit), family unit = dopt_rl.reward.family_units over the family's
train file. The value stored in the source entry is replaced when it differs (lab27/t1c/pool2 stores
|better - ordinary| of witnesses_private, which spec_v1 section 2 reserves for scoring). Where the rule has no value
(no objective at design #0, no prior evaluation, no family unit: T1pub Alfio_RAFFC), s_P is null: repair-phase entries
are kept (a repair-origin session never reads the scale), improve-phase entries are dropped and counted.

imp1 (path stage 5, 12-16; changes against rs1k's copy fd408496):
  --src     a family may carry its own phase, DIR:FAM/PHASE[,FAM/PHASE...]: only that source's entries of that phase
            are taken (the global --phase still applies to a family named without one). imp1's sources:
              pool_rs1             T1pub/repair, T3/repair, T4/repair   rs1's repair entries as assembled (1,199)
              lab27/t1c/pool2      T1pub/improve    the step-4 model's seed-1/2 train episodes, feasible-incumbent
                                                    prefixes (built 12-13 by the result-only cut rule)
              lab27/r5work/pool    T2pub/improve    the step-4 model's seed-1/2 episodes on the 50 train airfoils and
                                                    the feasible initial states
              a pool built from the drc shards (dopt_rl.pool build, DOPT_POOL_CUT=result)   T1pub/improve
  s_P       improve entries of the families in dopt_rl.reward.LOG_IMPROVE (T1pub, T2pub) carry s_P = 1
            (dopt_rl.reward.improve_scale; their reward is a log ratio and reads no scale), so they are no longer
            dropped where objective_scale has no value; the stored value goes to s_P_source_pool as before. Every other
            entry: the rule above, unchanged.
  --no-prefix-file   a file of prefix ids (one per line) left out and counted (improve starts whose restored incumbent
            has no positive finite objective, written by the restore check; empty when there is none).
  --copy    episode logs are copied, never hard-linked (the output shares no inode with a source pool).
  pool_report.json decision_states is keyed "<family> <- <source dir>".

Output (written to POOL_DIR.tmp, renamed at the end): pool.jsonl (the build's sort order), episodes/ (hard links, copies
across file systems), family_units.json, pool_report.json, pool.sha1. Exit 0 done; 2 inputs; 3 a rule above failed.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dopt_rl.reward import family_units, improve_scale, log_improve, objective_scale  # noqa: E402  (stdlib only)


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha1_of(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def die(rc, msg):
    print("ABORT: " + msg, file=sys.stderr)
    sys.exit(rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--train", action="append", required=True)
    ap.add_argument("--asis", action="append", default=[])
    ap.add_argument("--phase", action="append", default=[])
    ap.add_argument("--no-problem", nargs="*", default=[])
    ap.add_argument("--expect", action="append", default=[])
    ap.add_argument("--no-prefix-file", default=None)
    ap.add_argument("--copy", action="store_true")
    a = ap.parse_args()
    no_prefix = set()
    if a.no_prefix_file:
        with open(a.no_prefix_file, encoding="utf-8") as f:
            no_prefix = {line.split()[0] for line in f if line.strip()}
    phase_of = dict(spec.split("=", 1) for spec in a.phase)
    if any(v not in ("repair", "improve") for v in phase_of.values()):
        die(2, f"--phase values must be repair or improve: {phase_of}")

    train, train_md5 = {}, {}
    for spec in a.train:
        fam, rest = spec.split("=", 1)
        path, _, want = rest.partition(":") if not os.path.exists(rest) else (rest, "", "")
        if not os.path.exists(path):
            die(2, f"train file {path} missing")
        m = md5_of(path)
        if want and not m.startswith(want):
            die(2, f"{path}: md5 {m[:8]}, expected {want}")
        recs = [r for r in read_jsonl(path) if r.get("split") == "train"]
        train[fam] = {r["problem_id"]: r for r in recs}
        train_md5[fam] = m
    units = {}
    for fam, recs in train.items():
        units.update(family_units(recs.values(), lambda _name, fam=fam: fam))

    tmp = a.out.rstrip("/") + ".tmp"
    if os.path.exists(a.out):
        die(2, f"{a.out} exists (the pool is built once; a new pool gets a new name)")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "episodes"))

    entries, sources, drop = [], [], defaultdict(int)
    states = defaultdict(lambda: defaultdict(int))      # family -> "<phase>|<source>" -> train entries before --phase
    ep_logs = defaultdict(set)                           # family -> logs of episode ('base') entries
    header_ok = {}
    for spec in a.src:
        d, _, fams = spec.rpartition(":")
        src_phase = {}                                   # imp1: FAM/PHASE = this source's entries of that phase only
        for f in [f for f in fams.split(",") if f]:
            fam, _, ph = f.partition("/")
            if ph not in ("", "repair", "improve"):
                die(2, f"source {spec}: phase of {fam} must be repair or improve")
            src_phase[fam] = ph or phase_of.get(fam)
        fams = list(src_phase)
        pj = os.path.join(d, "pool.jsonl")
        if not os.path.exists(pj) or not fams:
            die(2, f"source {spec}: pool.jsonl missing or no family named")
        for f in fams:
            if f not in train and f not in a.asis:
                die(2, f"family {f} of source {d} has no --train file and is not --asis")
        rows = read_jsonl(pj)
        n_in = 0
        for e in rows:
            fam = e["family_id"]
            if fam not in fams:
                continue
            n_in += 1
            rec = None
            if fam not in a.asis:
                rec = train[fam].get(e["problem_id"])
                if rec is None:
                    drop[f"{fam}: problem not a train record of the family's file"] += 1
                    continue
            src_log = e["log"] if os.path.isabs(e["log"]) else os.path.join(d, e["log"])
            if src_log not in header_ok:
                with open(src_log, encoding="utf-8") as f:
                    hp = json.loads(f.readline()).get("problem") or {}
                header_ok[src_log] = (hp.get("problem_id"), hp.get("split"))
            if header_ok[src_log] != (e["problem_id"], "train"):
                drop[f"{fam}: episode header names {header_ok[src_log]}"] += 1
                continue
            skey = f"{fam} <- {d}"
            states[skey][f"{e['phase']}|{e['source']}"] += 1
            if e["source"] != "initial":
                ep_logs[skey].add(src_log)
            if src_phase[fam] not in (None, e["phase"]):
                continue
            if e["prefix_id"] in no_prefix:
                drop[f"{fam}: prefix in --no-prefix-file"] += 1
                continue
            if log_improve(fam, e["phase"]):             # imp1: log-ratio improve cell, no scale lookup
                sp = improve_scale(fam, e["phase"], None)
            elif rec is None:                            # --asis: the pool of record's own value
                sp = e.get("s_P")
            else:
                try:
                    sp = objective_scale(rec, units.get(fam))
                except ValueError:
                    sp = None
            if sp is None and e["phase"] != "repair":
                drop[f"{fam}: improve entry of a problem without s_P"] += 1
                continue
            e = dict(e)
            if e.get("s_P") != sp:
                e["s_P_source_pool"] = e.get("s_P")
            e["s_P"] = sp
            rel = os.path.join("episodes", os.path.basename(src_log))
            dst = os.path.join(tmp, rel)
            if os.path.exists(dst):
                if not os.path.samefile(dst, src_log) and md5_of(dst) != md5_of(src_log):
                    die(3, f"two different episode logs named {os.path.basename(src_log)}")
            elif a.copy:
                shutil.copy2(src_log, dst)
            else:
                try:
                    os.link(src_log, dst)
                except OSError:
                    shutil.copy2(src_log, dst)
            e["log"] = rel.replace(os.sep, "/")
            e["_src_dir"] = d                            # report only; removed before the entry is written
            entries.append(e)
        sources.append({"dir": d, "families": fams, "phase": {f: src_phase[f] for f in fams},
                        "pool_sha1": sha1_of(pj), "entries_of_these_families": n_in})

    ids = [e["prefix_id"] for e in entries]
    if len(set(ids)) != len(ids):
        die(3, "duplicate prefix_id across the sources")
    bad = sorted({e["problem_id"] for e in entries} & set(a.no_problem))
    if bad:
        die(3, f"excluded problems present: {bad}")
    probs = defaultdict(set)
    for e in entries:
        probs[e["family_id"]].add(e["problem_id"])
    for spec in a.expect:
        fam, n = spec.split("=")
        if len(probs.get(fam, ())) != int(n):
            die(3, f"{fam}: entries span {len(probs.get(fam, ()))} train problems, expected {n}")

    entries.sort(key=lambda e: (e["family_id"], e["problem_id"], e["source"], e["upto"], e["prefix_id"]))
    by, by_cell = defaultdict(int), defaultdict(int)
    by_cp, by_cs = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int))
    for e in entries:
        by[e["stratum"]] += 1
        cell = f"{e['family_id']}|{e['phase']}"
        by_cell[cell] += 1
        by_cp[cell][e["problem_id"]] += 1
        by_cs[cell][e.pop("_src_dir")] += 1
    with open(os.path.join(tmp, "pool.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    with open(os.path.join(tmp, "family_units.json"), "w", encoding="utf-8") as f:
        json.dump(units, f, indent=1)
    sha = sha1_of(os.path.join(tmp, "pool.jsonl"))
    report = {"n_prefixes": len(entries), "by_stratum": dict(sorted(by.items())),
              "problems": {f: len(v) for f, v in sorted(probs.items())},
              "by_source": {s: sum(1 for e in entries if e["source"] == s) for s in sorted({e["source"] for e in entries})},
              "s_P_null": {f: sorted({e["problem_id"] for e in entries if e["family_id"] == f and e["s_P"] is None})
                           for f in sorted(probs)},
              "s_P_replaced": sum(1 for e in entries if "s_P_source_pool" in e),
              "phase_filter": phase_of, "asis": sorted(a.asis),
              "decision_states": {f: dict(sorted(v.items()), episodes=len(ep_logs[f])) for f, v in sorted(states.items())},
              "dropped": dict(sorted(drop.items())), "family_units": units, "train_md5": train_md5,
              "sources": sources, "episodes": len(os.listdir(os.path.join(tmp, "episodes"))), "pool_sha1": sha,
              "by_cell": dict(sorted(by_cell.items())), "by_cell_problem": {c: dict(sorted(v.items()))
                                                                            for c, v in sorted(by_cp.items())},
              "by_cell_source_dir": {c: dict(sorted(v.items())) for c, v in sorted(by_cs.items())},
              "s_P_from": "1 on improve entries of T1pub / T2pub (dopt_rl.reward.improve_scale: log-ratio cells); else "
                          "dopt_rl.reward.objective_scale on the family's train record (|design-0 objective|, else the "
                          "first supplied prior evaluation, else the family unit); null where the rule has no value; "
                          "--asis families keep the source pool's value"}
    with open(os.path.join(tmp, "pool_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(tmp, "pool.sha1"), "w", encoding="utf-8") as f:
        f.write(sha + "\n")
    os.rename(tmp, a.out)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
