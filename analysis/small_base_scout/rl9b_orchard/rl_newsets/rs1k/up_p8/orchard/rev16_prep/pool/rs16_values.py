"""rs16_values.py split ENUM16 CAPPED_ENUM | need ENUM16 (plain python, stored files): `split` takes the installed values of the windows the
capped pool already valued (value_out*.jsonl of mpr1's pool) into value_have.jsonl and writes the rest as value_in.jsonl; `need` counts
the finishes and operator runs those windows still miss and writes the operator requests."""
import collections
import json
import os
import sys


def main():
    op, en = sys.argv[1:3]
    ent = [json.loads(l) for l in open(en + "/entries0.jsonl")]
    if op == "split":
        cap, val = sys.argv[3], {}
        for f in ("value_out.jsonl", "value_out_t4.jsonl", "value_out_t1.jsonl"):
            if os.path.exists(f"{cap}/{f}"):
                for l in open(f"{cap}/{f}", encoding="utf-8"):
                    if l.endswith("\n"):
                        r = json.loads(l)
                        if r["id"] not in val or "error" in val[r["id"]]:
                            val[r["id"]] = r
        n = collections.Counter()
        with open(en + "/value_have.jsonl", "w") as h, open(en + "/value_in.jsonl", "w") as f:
            for e in ent:
                v = val.get(e["cand"]) if e["cand"] is not None else None
                if v and "error" not in v and not v.get("werr") and v.get("G") is not None:
                    h.write(json.dumps({**v, "id": e["id"]}) + "\n")
                    n[e["cell"] + " | have"] += 1
                else:
                    f.write(json.dumps({"id": e["id"], "log": e["log"], "upto0": e["upto0"], "upto1": e["upto1"], "action": e["action"],
                                        "t4": e["cell"].startswith("T4")}) + "\n")
                    n[e["cell"] + " | to value"] += 1
        print(json.dumps(dict(sorted(n.items())), indent=1))
        return
    c = {e["id"]: e["cell"] for e in ent}
    n, ops, t4 = collections.Counter(), {}, set()
    for r in map(json.loads, open(en + "/need.jsonl")):
        n[c[r["id"]] + (" | error" if r["error"] else " | needs runs" if r["need"] else " | cached")] += 1
        if r["error"] and n["shown"] < 3:
            n["shown"] += 1
            print(r["error"])
        for x in r["need"]:
            if isinstance(x, dict):
                ops[x["base"]] = x
            else:
                t4.add(tuple(x))
    json.dump(sorted(t4), open(en + "/need_t4.json", "w"))
    with open(en + "/need_t1.jsonl", "w") as f:
        for x in ops.values():
            f.write(json.dumps(x) + "\n")
    print(json.dumps(dict(sorted(n.items())), indent=1), "\nT4 finishes to run", len(t4), "| T1pub operator runs", len(ops))


main()
