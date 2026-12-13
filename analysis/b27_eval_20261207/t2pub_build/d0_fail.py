import json, sys
D = "/trace/scratch/biosimmlab/wxu2/dopt/data/families/t2pub_v1/"
for split in ("heldout", "train"):
    for l in open(D + split + ".jsonl"):
        r = json.loads(l)
        res = r["reading0"]["result"]
        if res["feasible"]:
            continue
        pts = res["diagnostics"]["native"]["points"]
        cd = {k: (None if v is None else v.get("CD")) for k, v in pts.items()}
        print(r["problem_id"], split, r["spec"]["Re"], cd, res["diagnostics"]["native"].get("passes"), "|", res.get("failure"))
