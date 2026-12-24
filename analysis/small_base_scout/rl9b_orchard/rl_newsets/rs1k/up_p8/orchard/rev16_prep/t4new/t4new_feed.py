"""t4new_feed.py ALL RECORDS ROUNDS_JSON OPEN (plain python, drc): RECORDS (read by t4new_ep.py) = the boards of ALL with the 7-component
boards cut to the first (complete rounds + OPEN + 7-component boards that left by membership (d)), so that OPEN rounds run at once (the
server's KV cache holds about 25 requests with the draft head). Ends with OUT/STOP."""
import json
import os
import sys
import time

al, rec, rj, op = sys.argv[1:5]
idx = lambda r: int(r["problem_id"].split("_")[-1])                    # noqa: E731
while not os.path.exists(os.path.dirname(rj) + "/STOP"):
    try:
        R = json.load(open(rj))
        a = sorted((json.loads(l) for l in open(al)), key=idx)
        s = [r for r in a if r["group_id"].endswith("/n7")]
        keep = {r["problem_id"] for r in s[:R["complete_rounds"] + int(op) + sum(b in {r["problem_id"] for r in s} for b in R["left_by_d"])]}
        out = "".join(json.dumps(r) + "\n" for r in a if not r["group_id"].endswith("/n7") or r["problem_id"] in keep)
        if out != open(rec).read():
            open(rec + ".feed", "w").write(out)
            os.replace(rec + ".feed", rec)
            print(time.strftime("%F %T"), "7-component boards open", len(keep), "of", len(s), flush=True)
    except (OSError, ValueError) as e:
        print(time.strftime("%F %T"), repr(e)[:200], flush=True)
    time.sleep(60)
