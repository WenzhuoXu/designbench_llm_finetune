"""cbd1 Stream 1 (SFT_GEMINI.md 3.2 Stream 1 + coordinator gate 12-21): the beam roots, read from stored records only.

Scope: method and data only.

Roots (design #0 of each training problem; stored splits verbatim, no counts by eye):
  T4     every pool_pkb1 entry with source "initial" and family T4 (47 improve#sheets + 41 repair = 88 boards), 1 root
  T3     the problems of mfr1's T3|improve archive warm seed (mfr1_prep/arch_seed/arch_seed.jsonl, 50 frames), each
         started from its pool_pkb1 "initial" entry (design #0), 1 root
  T1pub  every pool_pkb1 "initial" T1pub entry (9 circuits) x 3 roots (S = 3 seeds)
Every start log must carry split == "train" in its header. Writes roots.json and files.txt (the start logs to copy).
usage: python3 make_roots.py POOL_DIR ARCH_SEED_JSONL OUT_DIR
"""
import json
import os
import sys

pool_dir, arch, out = sys.argv[1:4]
init = {}
for ln in open(os.path.join(pool_dir, "pool.jsonl"), encoding="utf-8"):
    e = json.loads(ln)
    if e.get("source") == "initial":
        assert int(e["upto"]) == 0, e["prefix_id"]
        init.setdefault((e["family"], e["problem_id"]), e)
t3 = sorted({json.loads(ln)["problem_id"] for ln in open(arch, encoding="utf-8") if ln.strip()})
roots, files = [], []
for (fam, pid), e in sorted(init.items()):
    if fam == "T4":
        seeds = [0]
    elif fam == "T1pub":
        seeds = [0, 1, 2]
    elif fam == "T3" and pid in t3:
        seeds = [0]
    else:
        continue
    log = os.path.join(pool_dir, e["log"])
    h = json.loads(open(log, encoding="utf-8").readline())
    assert h["type"] == "header" and h["problem_id"] == pid and h.get("split") == "train", (log, h.get("split"))
    files.append(e["log"])
    for s in seeds:
        roots.append({"root_id": f"{pid}__r{s}", "family": fam, "problem_id": pid, "seed": s, "log": e["log"],
                      "phase": e["phase"], "prefix_id": e["prefix_id"]})
cnt = {}
for r in roots:
    cnt[r["family"]] = cnt.get(r["family"], 0) + 1
missing = sorted(set(t3) - {p for (f, p) in init if f == "T3"})
os.makedirs(out, exist_ok=True)
json.dump({"roots": roots, "counts": cnt, "t3_archive_problems": len(t3), "t3_without_initial": missing,
           "pool": os.path.abspath(pool_dir), "arch_seed": os.path.abspath(arch)},
          open(os.path.join(out, "roots.json"), "w"), indent=1)
open(os.path.join(out, "files.txt"), "w").write("\n".join(sorted(set(files))) + "\n")
print(json.dumps({"counts": cnt, "t3_archive_problems": len(t3), "t3_without_initial": missing}))
