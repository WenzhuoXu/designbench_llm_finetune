"""t4new_merge.py T4NEW_DIR: one run/rounds.json over the two machines' episodes. The board list is split by index (t4new_split.py): drc holds
the first boards of every component count, Orchard the later ones. Rounds = drc's complete rounds (run/rounds_drc.json), then Orchard's
(run_orch/rounds.json), each one board per component count in index order; Orchard's episodes are copied into run/ep (temp name + rename).
A board on both sides, a round without four boards or an episode without a footer stops the merge."""
import json
import os
import shutil
import sys

t = sys.argv[1]
a = json.load(open(t + "/run/rounds_drc.json"))
b = json.load(open(t + "/run_orch/rounds.json")) if os.path.exists(t + "/run_orch/rounds.json") else {"boards": [], "left_by_d": []}
grp = {r["problem_id"]: r["group_id"][-2:] for r in map(json.loads, open(t + "/records.jsonl"))}
R = [list(x) for x in a["boards"]] + [list(x) for x in b["boards"]]
ids = [x for r in R for x in r]
assert len(ids) == len(set(ids)), "a board in two rounds"
for r in R:
    assert len(r) == 4 and len({grp[x] for x in r}) == 4, r
for r in b["boards"]:
    for x in r:
        s, d = f"{t}/run_orch/ep/{x}.jsonl", f"{t}/run/ep/{x}.jsonl"
        if not os.path.exists(d):
            shutil.copyfile(s, d + ".tmp")
            os.replace(d + ".tmp", d)
for x in ids:
    with open(f"{t}/run/ep/{x}.jsonl", "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 200000))
        assert json.loads(f.read().split(b"\n")[-2])["type"] == "footer", x
out = {"complete_rounds": len(R), "boards": R, "left_by_d": sorted(set(a["left_by_d"]) | set(b["left_by_d"])),
       "drc_rounds": len(a["boards"]), "orchard_rounds": len(b["boards"])}
json.dump(out, open(t + "/run/rounds.json.tmp", "w"))
os.replace(t + "/run/rounds.json.tmp", t + "/run/rounds.json")
print("rounds:", len(R), "drc", len(a["boards"]), "orchard", len(b["boards"]), "left by (d):", out["left_by_d"])
