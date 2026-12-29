"""cmp_stacks.py OUT WORKERS: the stored bank designs (bases, generated starts; solved on lab27/t1ope/stack) solved again on lab27/t1opw/stack; reading text
compared byte for byte, and the stored result without late_err. One writer, resumable. Exit 0 when every design is compared."""
import collections
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from dopt.families import load_env

ROOT = os.environ["GST18_ROOT"]
P = {json.loads(l)["problem_id"][6:]: json.loads(l) for l in open(ROOT + "/lab27/t1op/data/train_t1op.jsonl")}
ENV = {}


def strip(r):
    r = json.loads(json.dumps(r))
    (((r.get("diagnostics") or {}).get("native") or {}).get("metrics") or {}).pop("late_err", None)
    return r


def one(v):
    if v["c"] not in ENV:
        ENV[v["c"]] = load_env(P[v["c"]])
    e = ENV[v["c"]]
    r = e.solve({"params": v["params"]})
    t, j = e.render(r), json.loads(json.dumps(r.to_json()))
    had = "late_err" in (((v["result"].get("diagnostics") or {}).get("native") or {}).get("metrics") or {})
    new = "late_err" in (((j.get("diagnostics") or {}).get("native") or {}).get("metrics") or {})
    o = {"id": v["id"], "kind": v["kind"], "text_equal": t == v["text"], "result_equal": strip(j) == strip(v["result"]),
         "stored_has_late_err": had, "this_has_late_err": new, "printed": "late_err" in v["text"]}
    if not o["text_equal"]:
        o["stored"], o["this"] = v["text"], t
    return o


if __name__ == "__main__":
    out, nw = sys.argv[1], int(sys.argv[2])
    rows = [json.loads(l) for f in ("bases", "starts") for l in open(ROOT + "/gst18_prep/b/bank/%s.jsonl" % f)]
    todo, skipped = [r for r in rows if "text" in r], sum("text" not in r for r in rows)
    done = {}
    if os.path.exists(out):
        done = {json.loads(l)["id"]: json.loads(l) for l in open(out) if l.endswith("\n")}
    print("designs", len(todo), "without a stored reading", skipped, "done", len(done), flush=True)
    t0 = time.time()

    def tally():
        c = collections.Counter()
        for o in done.values():
            c[o["kind"], "n"] += 1
            for k in ("text_equal", "result_equal", "stored_has_late_err", "this_has_late_err", "printed"):
                c[o["kind"], k] += o[k]
        return {" ".join(k): n for k, n in sorted(c.items())}
    with ProcessPoolExecutor(nw) as ex, open(out, "a") as f:
        fs = [ex.submit(one, r) for r in todo if r["id"] not in done]
        for i, x in enumerate(as_completed(fs), 1):
            o = x.result()
            done[o["id"]] = o
            f.write(json.dumps(o) + "\n")
            f.flush()
            if i % 200 == 0:
                print("%.0f s" % (time.time() - t0), tally(), flush=True)
    print("FINAL", tally(), flush=True)
