"""imp1: the drc shards' prefix pool, written per episode as each finishes (the build of pool_build_imp1.py, unchanged
rule: every call re-solved, the 12-13 result-only cut, DOPT_POOL_PHASE=improve), so that the episodes verified by
install time can be folded in. Files in shard order (seed3's nine circuits first). --feasible-only: only the episodes
whose stored records hold a feasible design (DOPT_POOL_PHASE=improve takes nothing from the others).
  run       python drc_pool_inc.py run --problems TRAIN --runs ROOT --tokenizer TOK --out OUT [--workers N]
            -> OUT/episodes/*.jsonl, OUT/by_file.jsonl (one line per finished file: file, entries, stats)
  finalize  python drc_pool_inc.py finalize --out OUT --dest DEST   (plain python3) -> DEST/pool.jsonl, episodes/,
            pool_report.json from the finished files only (DEST built as DEST.tmp, renamed)
"""
import argparse, glob, json, os, shutil, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # imp1_prep: pool_build_imp1.py


def run(a):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import pool_build_imp1 as B
    from dopt.context import MAX_MODEL_LEN
    os.makedirs(os.path.join(a.out, "episodes"), exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.runs, "*", "*.jsonl")),
                   key=lambda f: (os.path.basename(os.path.dirname(f)), os.path.basename(f)))
    doneset = set()
    bf = os.path.join(a.out, "by_file.jsonl")
    if os.path.exists(bf):
        doneset = {json.loads(l)["file"] for l in open(bf) if l.strip()}
    files = [f for f in files if f not in doneset]
    if a.feasible_only:   # only an episode whose stored records reach a feasible design can give an improve prefix
        def feas(f):
            for l in open(f, encoding="utf-8"):
                r = json.loads(l)
                res = (r.get("node") or {}).get("result") or {} if r.get("type") in ("supplied", "decision") else {}
                if res.get("feasible") and res.get("objective") is not None:
                    return True
            return False
        files = [f for f in files if feas(f)]
    init = ([a.problems], a.tokenizer, a.out, 2, MAX_MODEL_LEN, 1024, 8000, 3)
    print(f"[drc inc] {len(files)} files to verify ({len(doneset)} done before)", flush=True)
    with ProcessPoolExecutor(max(1, a.workers), initializer=B._init_worker, initargs=init) as ex, \
            open(bf, "a", encoding="utf-8", newline="\n") as fo:
        futs = {ex.submit(B._episodes_of_file, f): f for f in files}
        for fu in as_completed(futs):
            r = fu.result()
            fo.write(json.dumps({"file": futs[fu], "entries": r["entries"], "stats": r["stats"]}) + "\n")
            fo.flush()
            print(f"[drc inc] done {os.path.basename(futs[fu])}: {len(r['entries'])} entries {r['stats']}", flush=True)


def finalize(a):
    rows = [json.loads(l) for l in open(os.path.join(a.out, "by_file.jsonl")) if l.strip()]
    tmp = a.dest + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "episodes"))
    ents, st = [], Counter()
    for r in rows:
        for k, v in r["stats"].items():
            st[k] += v
        for e in r["entries"]:
            shutil.copy2(os.path.join(a.out, e["log"]), os.path.join(tmp, e["log"]))
            ents.append(e)
    ents.sort(key=lambda e: (e["family_id"], e["problem_id"], e["source"], e["upto"], e["prefix_id"]))
    with open(os.path.join(tmp, "pool.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for e in ents:
            f.write(json.dumps(e) + "\n")
    rep = {"n_prefixes": len(ents), "files_finished": len(rows), "files": [r["file"] for r in rows], "episodes": dict(st),
           "by_problem": dict(Counter(e["problem_id"] for e in ents)), "cut": "result", "phase": "improve"}
    json.dump(rep, open(os.path.join(tmp, "pool_report.json"), "w"), indent=1)
    os.rename(tmp, a.dest)
    print(json.dumps({k: rep[k] for k in ("n_prefixes", "files_finished", "episodes", "by_problem")}))


ap = argparse.ArgumentParser()
ap.add_argument("step", choices=["run", "finalize"])
ap.add_argument("--problems"); ap.add_argument("--runs"); ap.add_argument("--tokenizer")
ap.add_argument("--out", required=True); ap.add_argument("--dest"); ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--feasible-only", action="store_true")
a = ap.parse_args()
run(a) if a.step == "run" else finalize(a)
