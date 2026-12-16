"""imp1 (path stage 5): fixed starts from the stored Flash continuations (coordinator 12-16 01:40 item 5: "the stored Flash
continuations as extra fixed starts where they restore"). Each log in imp1_prep/flash/C is one continuation by
deepseek-v4.1-flash from a stored state of a lab27 step-4 T1pub training episode (header "branch": from_episode,
at_decision); its records hold the whole history. Prefixes: upto = at_decision + 1 .. end (the states after Flash's own
decisions), plus upto = at_decision (the stored state itself) from the "_0" continuation of each state only, so a state
enters once. A prefix is kept where it RESTORES: Episode.from_log(resolve=False) without mismatch, the check the harness
worker applies at open (dopt_rl/harness_worker.py op_open); no call is re-solved. Then the same admission as every pool
entry (pool_build_imp1.py _add_prefixes = impl_imp1 dopt_rl/pool.py build: not done, >= 2 calls left, prompt fits,
DOPT_POOL_PHASE=improve: a feasible incumbent held). Source label "flash".
  DOPT_POOL_PHASE=improve python flash_pool_imp1.py --problems TRAIN --flash DIR --tokenizer TOK --out OUT --workers N
"""
import argparse, glob, json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # imp1_prep: pool_build_imp1.py
import pool_build_imp1 as B  # noqa: E402


def one(path):
    from dopt.context import DEFAULT_CFG
    from dopt.replay import read_log
    st, out = defaultdict(int), []
    for recs in read_log(path):
        h = recs[0]
        p = h["problem"]
        if p["problem_id"] not in B._W["train"] or p.get("split") != "train":
            st["not_train"] += 1
            continue
        if recs[-1].get("type") != "footer" or recs[-1].get("failed"):
            st["failed_or_unfinished"] += 1
            continue
        k_rec = int({**DEFAULT_CFG, **(h.get("context_cfg") or {})}["k_recent"])
        if int(h.get("think_budget_tokens") or -1) != B._W["think_budget"] or k_rec != B._W["k_recent"]:
            st["other_settings"] += 1
            continue
        at = int((h.get("branch") or {}).get("at_decision", -1))
        if at < 0:
            st["no_branch"] += 1
            continue
        n_dec = sum(1 for r in recs if r["type"] == "decision")
        t_from = at if os.path.basename(path).endswith("_0.jsonl") else at + 1
        e = B._add_prefixes(recs, "flash", t_from, n_dec)
        st["episodes"] += 1
        st["candidates"] += max(0, n_dec - t_from + 1)
        out += e
    return {"entries": out, "stats": dict(st)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", required=True)
    ap.add_argument("--flash", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    from dopt.context import MAX_MODEL_LEN
    os.makedirs(os.path.join(a.out, "episodes"), exist_ok=True)
    init = ([a.problems], a.tokenizer, a.out, 2, MAX_MODEL_LEN, 1024, 8000, 3)
    files = sorted(glob.glob(os.path.join(a.flash, "*.jsonl")))
    entries, stats = [], defaultdict(int)
    with ProcessPoolExecutor(max(1, a.workers), initializer=B._init_worker, initargs=init) as ex:
        for fu in as_completed([ex.submit(one, f) for f in files]):
            r = fu.result()
            entries += r["entries"]
            for k, v in r["stats"].items():
                stats[k] += v
    entries.sort(key=lambda e: (e["family_id"], e["problem_id"], e["source"], e["upto"], e["prefix_id"]))
    by = defaultdict(int)
    for e in entries:
        by[f"{e['problem_id']}|{e['phase']}"] += 1
    rep = {"n_prefixes": len(entries), "n_files": len(files), "stats": dict(stats), "by_problem_phase": dict(sorted(by.items())),
           "rule": "restore (from_log resolve=False, no mismatch) + pool admission; improve only; no re-solve",
           "phase": os.environ.get("DOPT_POOL_PHASE")}
    with open(os.path.join(a.out, "pool_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    tmp = os.path.join(a.out, "pool.jsonl.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    os.replace(tmp, os.path.join(a.out, "pool.jsonl"))
    print(json.dumps({k: rep[k] for k in ("n_prefixes", "n_files", "stats")}))


if __name__ == "__main__":
    main()
