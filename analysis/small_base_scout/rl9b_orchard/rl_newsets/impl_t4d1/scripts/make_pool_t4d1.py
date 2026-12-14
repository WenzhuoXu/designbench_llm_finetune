"""t4d1 start-state pool: the T4 v4.2 (rev2 solver) prefixes of a stored pool, each with its draw class.

Scope: method and data only.

Specification: PLAN_t4disc_20261214.md A4 (draw classes with entry flags), A7 (the stored new-solver pool plus initial
states), A8 (boards 0048 and 0070 out). No episode is run and no solver is called: each prefix is restored from its
compact log exactly as the harness worker does (Episode.from_log, resolve False) and its class is read off the restored
state by the function the learner store uses online (dopt_rl/t4val.py end_class).

  PYTHONPATH=<harness>:<impl_t4d1> DOPT_T4D1_KIT=<kit> python make_pool_t4d1.py --src SRC_POOL \
      --train TRAIN_JSONL[:MD5PREFIX] --drop T4_board_0048 T4_board_0070 (--out POOL_DIR | --report FILE)

  --src     source pool directory (pool.jsonl + episodes/); of record: dopt_b1_9b/lab27/r5work/pool (the step-4 model's
            seed-1/2 episodes on the 50 v4.2 train boards, rev2 solver, plus the 50 initial states). Entries of other
            families are left behind.
  --train   the family's train file; an entry is kept only when its problem is a split-'train' record of it and the
            header of its episode log names the same problem with split 'train' (make_pool_rs1.py's rule).
  --drop    problem ids left out (plan A8).
  --report  write only the report (no pool directory): the page's numbers before the install.

Entry flags (field `cls`; the cell of every class is T4|improve, plan A4):
  phase repair (no feasible design in the tree)             -> no class, drawn by the key T4|repair
  phase improve, current design raw-feasible                -> 'sheets' if the problem's design #0 carries a sheet, else 'bare'
  phase improve, current design raw-infeasible, not diverged,
    class (sheet materials, rotations, positions) differs
    from its parent's (amendment of 12-14 to A4)             -> 'post'
  phase improve, anything else (infeasible inside its parent's class; diverged)  -> left out, counted
s_P: dopt_rl.reward.objective_scale on the train record (make_pool_rs1.py's rule; read only by the repair reward's
bookkeeping, never by the finished-class return).

Report numbers used by scripts/quotas_t4d1.py (r2 1.4, recomputed on this pool):
  r_rep       repair decision states / all decision states of the stored episodes (source 'base') on the kept boards
  share_post  'post' decision states / improve decision states of the stored episodes (source 'base') on the kept boards
Exit 0 done; 2 inputs; 3 a rule failed.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dopt.episode import Episode  # noqa: E402
from dopt.families import make_env  # noqa: E402
from dopt.replay import read_log  # noqa: E402
from dopt_rl import t4val  # noqa: E402
from dopt_rl.reward import family_units, objective_scale  # noqa: E402

FAM = "T4"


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


def classify(log_path, family, uptos):
    """{upto: (phase, cls, why)} for the prefixes of one episode log; the board is loaded once."""
    recs = [dict(r) for r in read_log(log_path)[0]]
    env = make_env(family)
    out, loaded = {}, False
    for u in sorted(set(uptos)):
        ep, mism = Episode.from_log(recs, env, upto=int(u), resolve=False, branch=True, actor={"kind": "pool"},
                                    method="b1")
        if not loaded:
            env.load = lambda _p: None          # the same board for every prefix of this log
            loaded = True
        if mism:
            die(3, f"{log_path} upto {u}: {mism[:1]}")
        if ep.incumbent() is None:
            out[u] = ("repair", None, None)
            continue
        cls = t4val.end_class(ep)
        why = None
        if cls is None:
            cur = ep.nodes[ep.current]
            why = "diverged" if cur.result.failure else "infeasible, same class as its parent"
        out[u] = ("improve", cls, why)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--out")
    ap.add_argument("--report")
    a = ap.parse_args()
    if bool(a.out) == bool(a.report):
        die(2, "give --out or --report")
    path, _, want = a.train.partition(":") if not os.path.exists(a.train) else (a.train, "", "")
    if not os.path.exists(path):
        die(2, f"train file {path} missing")
    tmd5 = md5_of(path)
    if want and not tmd5.startswith(want):
        die(2, f"{path}: md5 {tmd5[:8]}, expected {want}")
    train = {r["problem_id"]: r for r in read_jsonl(path) if r.get("split") == "train"}
    units = family_units(train.values(), lambda _name: FAM)
    pj = os.path.join(a.src, "pool.jsonl")
    if not os.path.exists(pj):
        die(2, f"{pj} missing")
    if a.out and os.path.exists(a.out):
        die(2, f"{a.out} exists (the pool is built once; a new pool gets a new name)")

    drop = defaultdict(int)
    rows, by_log = [], defaultdict(list)
    for e in read_jsonl(pj):
        if e["family_id"] != FAM:
            continue
        if e["problem_id"] in a.drop:
            drop[f"board dropped (plan A8): {e['problem_id']}"] += 1
            continue
        if e["problem_id"] not in train:
            drop["problem not a train record of the family's file"] += 1
            continue
        src_log = e["log"] if os.path.isabs(e["log"]) else os.path.join(a.src, e["log"])
        rows.append((e, src_log))
        by_log[src_log].append(int(e["upto"]))
    cls_of = {}
    for src_log, uptos in sorted(by_log.items()):
        with open(src_log, encoding="utf-8") as f:
            hp = json.loads(f.readline()).get("problem") or {}
        if hp.get("split") != "train":
            die(3, f"{src_log}: header split {hp.get('split')}")
        fam = next(e["family"] for e, lg in rows if lg == src_log)
        for u, v in classify(src_log, fam, uptos).items():
            cls_of[(src_log, u)] = v

    entries = []
    states = defaultdict(int)                   # "<source>|<phase>|<class or reason>" over every kept-board state
    for e, src_log in rows:
        phase, cls, why = cls_of[(src_log, int(e["upto"]))]
        if phase != e["phase"]:
            die(3, f"{e['prefix_id']}: stored phase {e['phase']}, restored {phase}")
        states[f"{e['source']}|{phase}|{cls or why or '-'}"] += 1
        if phase == "improve" and cls is None:
            drop[f"improve state outside the draw classes: {why}"] += 1
            continue
        rec = train[e["problem_id"]]
        try:
            sp = objective_scale(rec, units.get(FAM))
        except ValueError:
            sp = None
        if sp is None and phase != "repair":
            drop["improve entry of a problem without s_P"] += 1
            continue
        e = dict(e)
        if e.get("s_P") != sp:
            e["s_P_source_pool"] = e.get("s_P")
        e["s_P"] = sp
        if cls is not None:
            e["cls"] = cls
        e["_src_log"] = src_log
        entries.append(e)

    def n(source=None, phase=None, cls=None, only_kept=False):
        t = 0
        for k, v in states.items():
            s, p, c = k.split("|", 2)
            if (source is None or s == source) and (phase is None or p == phase) and (cls is None or c == cls):
                t += v
        return t

    base_all, base_rep, base_imp, base_post = n("base"), n("base", "repair"), n("base", "improve"), n("base", "improve", "post")
    by_cls = defaultdict(lambda: defaultdict(int))
    probs = defaultdict(set)
    for e in entries:
        k = "repair" if e["phase"] == "repair" else e["cls"]
        by_cls[k][e["source"]] += 1
        probs[k].add(e["problem_id"])
    report = {
        "family": FAM, "source_pool": a.src, "source_pool_sha1": sha1_of(pj), "train_file": path, "train_md5": tmd5,
        "boards_dropped": sorted(a.drop), "boards": len({e["problem_id"] for e in entries}),
        "n_prefixes": len(entries),
        "by_class": {k: dict(sorted(v.items()), total=sum(v.values())) for k, v in sorted(by_cls.items())},
        "boards_by_class": {k: len(v) for k, v in sorted(probs.items())},
        "decision_states": dict(sorted(states.items())),
        "base_states": {"all": base_all, "repair": base_rep, "improve": base_imp, "post": base_post},
        "r_rep": base_rep / base_all if base_all else None,
        "share_post": base_post / base_imp if base_imp else None,
        "by_stratum": {}, "dropped": dict(sorted(drop.items())), "family_units": units,
        "kit_scorer_md5": md5_of(os.path.join(os.environ["DOPT_T4D1_KIT"], "t4d1_score.py")),
    }
    by = defaultdict(int)
    for e in entries:
        by[e["stratum"] + ("#" + e["cls"] if e.get("cls") else "")] += 1
    report["by_stratum"] = dict(sorted(by.items()))
    if a.report:
        with open(a.report, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=1)
        print(json.dumps(report, indent=1))
        return

    tmp = a.out.rstrip("/") + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "episodes"))
    ids = [e["prefix_id"] for e in entries]
    if len(set(ids)) != len(ids):
        die(3, "duplicate prefix_id")
    for e in entries:
        src_log = e.pop("_src_log")
        rel = os.path.join("episodes", os.path.basename(src_log))
        dst = os.path.join(tmp, rel)
        if not os.path.exists(dst):
            try:
                os.link(src_log, dst)
            except OSError:
                shutil.copy2(src_log, dst)
        e["log"] = rel.replace(os.sep, "/")
    entries.sort(key=lambda e: (e["family_id"], e["problem_id"], e["source"], e["upto"], e["prefix_id"]))
    with open(os.path.join(tmp, "pool.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    with open(os.path.join(tmp, "family_units.json"), "w", encoding="utf-8") as f:
        json.dump(units, f, indent=1)
    report["pool_sha1"] = sha1_of(os.path.join(tmp, "pool.jsonl"))
    report["episodes"] = len(os.listdir(os.path.join(tmp, "episodes")))
    with open(os.path.join(tmp, "pool_report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(tmp, "pool.sha1"), "w", encoding="utf-8") as f:
        f.write(report["pool_sha1"] + "\n")
    os.rename(tmp, a.out)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
