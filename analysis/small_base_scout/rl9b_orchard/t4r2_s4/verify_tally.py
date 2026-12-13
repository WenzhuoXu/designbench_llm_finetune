"""Replay verify of every T2pub episode (dopt.replay.verify_file, re-solves every call), all errors tallied per episode.
"finished episode without a score" is expected (no better witness yet); any other error is a replay mismatch.
  python verify_tally.py EPISODE_DIR PROBLEMS OUT_JSON [WORKERS]"""
import collections
import glob
import json
import os
import sys
from multiprocessing import Pool

EXPECTED = "finished episode without a score"


def one(args):
    path, prob_path = args
    from dopt.families import make_env
    from dopt.replay import verify_file
    P = {json.loads(l)["problem_id"]: json.loads(l) for l in open(prob_path)}
    try:
        errs = [e for r in verify_file(path, make_env, P) for e in r.get("errors", [])]   # one report per logged episode
    except Exception as e:
        errs = [{"t": None, "what": "verifier exception: %r" % e}]
    return os.path.basename(path), [e.get("what", "") for e in errs]


if __name__ == "__main__":
    ep_dir, prob, out = sys.argv[1:4]
    w = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    files = sorted(glob.glob(os.path.join(ep_dir, "**", "*.jsonl"), recursive=True))
    with Pool(w) as p:
        res = dict(p.map(one, [(f, prob) for f in files]))
    other = {k: [x for x in v if x != EXPECTED] for k, v in res.items()}
    C = collections.Counter(x[:80] for v in res.values() for x in v)
    rep = {"episodes": len(res), "only_expected": sum(1 for v in other.values() if not v),
           "with_other_errors": {k: v[:5] for k, v in other.items() if v}, "error_kinds": dict(C)}
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("episodes", "only_expected", "error_kinds")}))
    print("other:", json.dumps(rep["with_other_errors"])[:1500])
