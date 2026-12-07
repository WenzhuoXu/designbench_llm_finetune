"""pool_r3h_9b = pool_r3_9b without the 11 r3 add-on T2 problems within one thickness point of a held-out NACA code
(coordinator 12-07 15:25 item 1: held-out T2 keeps the distance from train it has today).

  python drop_pool_r3h.py R3_DIR V1_DIR OUT_DIR VET_JSON

- An add-on problem = a problem of pool_r3_9b that is not in pool_v1_9b. A T2 add-on problem is dropped when its NACA
  code has the camber digits of a held-out code and a thickness one point away (held-out codes from vet_r3add.json
  heldout_groups_record). The dropped codes must be the coordinator's list: 0418, 1511 x2, 2414, 2416 x3, 2517,
  4312 x2, 4517.
- Every other pool.jsonl line is written as the same bytes, in the same order; family_units.json is copied unchanged;
  no s_P is recomputed. pool_v1_9b's problems (train since v4) are never dropped.
- The caller hard-links pool_r3_9b/episodes into OUT_DIR/episodes and removes the dropped problems' initial-state logs
  after this script has listed them (OUT_DIR/dropped_logs.txt)."""
import hashlib
import json
import os
import sys
from collections import Counter

r3, v1, out, vet = sys.argv[1:5]
WANT = Counter({"0418": 1, "1511": 2, "2414": 1, "2416": 3, "2517": 1, "4312": 2, "4517": 1})
raw = open(os.path.join(r3, "pool.jsonl"), "rb").read()
lines = [l for l in raw.split(b"\n") if l.strip()]
E = [json.loads(l) for l in lines]
pids_v1 = {json.loads(l)["problem_id"] for l in open(os.path.join(v1, "pool.jsonl"), encoding="utf-8") if l.strip()}
held = json.load(open(vet))["T2"]["heldout_groups_record"]
held_codes = [g.split("NACA ")[-1] for g in held]


def near_heldout(code: str) -> bool:
    return any(code[:2] == h[:2] and abs(int(code[2:]) - int(h[2:])) == 1 for h in held_codes)


code_of = {}
for e in E:
    if e["family_id"] == "T2" and e["problem_id"] not in pids_v1:
        code_of[e["problem_id"]] = str(e["group_id"]).split("NACA ")[-1]
drop = sorted(p for p, c in code_of.items() if near_heldout(c))
got = Counter(code_of[p] for p in drop)
assert got == WANT, (dict(got), dict(WANT))
assert len(drop) == 11
dset = set(drop)
for e in E:
    if e["problem_id"] in dset:
        assert e["source"] == "initial" and e["upto"] == 0 and e["problem_id"] not in pids_v1, e["prefix_id"]
keep_l = [l for l, e in zip(lines, E) if e["problem_id"] not in dset]
keep_e = [e for e in E if e["problem_id"] not in dset]
drop_logs = sorted({e["log"] for e in E if e["problem_id"] in dset})
kept_logs = {e["log"] for e in keep_e}
assert not (set(drop_logs) & kept_logs)
units_src = open(os.path.join(r3, "family_units.json"), "rb").read()
assert units_src == open(os.path.join(v1, "family_units.json"), "rb").read()
with open(os.path.join(out, "family_units.json"), "wb") as f:
    f.write(units_src)
with open(os.path.join(out, "dropped_logs.txt"), "w", encoding="utf-8", newline="\n") as f:
    f.write("".join(x + "\n" for x in drop_logs))
addon = [e for e in keep_e if e["problem_id"] not in pids_v1]
rep = {
    "n_prefixes": len(keep_e), "from_pool_r3_9b": len(E), "dropped_entries": len(E) - len(keep_e),
    "dropped_problems": {p: code_of[p] for p in drop}, "heldout_codes": held_codes,
    "pool_r3_9b_sha1": hashlib.sha1(raw).hexdigest(),
    "family_units_sha1": hashlib.sha1(units_src).hexdigest(),
    "addon_initial_by_family": dict(sorted(Counter(e["family_id"] for e in addon).items())),
    "by_source": dict(sorted(Counter(e["source"] for e in keep_e).items())),
    "by_family": dict(sorted(Counter(e["family_id"] for e in keep_e).items())),
    "by_stratum": dict(sorted(Counter(e["stratum"] for e in keep_e).items())),
    "by_family_source": dict(sorted(Counter(f"{e['family_id']}|{e['source']}" for e in keep_e).items())),
    "problems_by_family": {f: len({e["problem_id"] for e in keep_e if e["family_id"] == f}) for f in ("T1", "T2", "T3", "T4")},
    "lines_byte_identical_to_pool_r3_9b": True,
}
with open(os.path.join(out, "pool_report.json"), "w", encoding="utf-8") as f:
    json.dump(rep, f, indent=1)
tmp = os.path.join(out, "pool.jsonl.tmp")
with open(tmp, "wb") as f:
    f.write(b"".join(l + b"\n" for l in keep_l))
os.replace(tmp, os.path.join(out, "pool.jsonl"))
print(json.dumps({k: rep[k] for k in ("n_prefixes", "dropped_entries", "dropped_problems", "addon_initial_by_family",
                                      "by_source")}))
