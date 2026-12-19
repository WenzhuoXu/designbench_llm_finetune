"""exr1: complete s_table_exr1.json's T2pub scales from design 0 itself. tables_exr1.py reads design 0 off node 0 of the
stored episodes; 5 of the 50 training airfoils have no initial-state episode in lab27's pool, so their s_P is taken from
the design-0 solve of t2cd_prewarm.py (the same XFOIL result: |CD(design 0)|); an airfoil whose design 0 has no CD on
this solver (no converged reading) takes the s_P its pool entries carry (lab27's entry scale, the value improve_scale
replaced by 1 in the flat sessions). Entries already present are unchanged and checked against the prewarm's value
(reported when they differ by more than 1e-9).
usage: python3 fill_stable_exr1.py S_TABLE.json T2CD_PREWARM.json POOL_DIR
"""
import json
import os
import sys

st_path, pw_path, pool_dir = sys.argv[1], sys.argv[2], sys.argv[3]
st = json.load(open(st_path))
pw = json.load(open(pw_path))
s = st["s_P"]
added, differ = {}, {}
for r in pw["per_problem"]:
    pid, cd = r["problem_id"], r.get("d0_cd")
    if cd is None:
        continue
    if pid not in s:
        s[pid] = abs(float(cd))
        added[pid] = s[pid]
    elif abs(float(s[pid]) - abs(float(cd))) > 1e-9:
        differ[pid] = [s[pid], abs(float(cd))]
from_pool = {}
ent = {}
for line in open(os.path.join(pool_dir, "pool.jsonl")):
    e = json.loads(line)
    if e.get("family_id") == "T2pub" and e.get("s_P") is not None:
        ent.setdefault(e["problem_id"], set()).add(abs(float(e["s_P"])))
for r in pw["per_problem"]:
    pid = r["problem_id"]
    if pid not in s and len(ent.get(pid, ())) == 1:
        s[pid] = next(iter(ent[pid]))
        from_pool[pid] = s[pid]
missing = sorted(r["problem_id"] for r in pw["per_problem"] if r["problem_id"] not in s)
st["filled_from_pool_entries"] = from_pool
st["filled_from_prewarm"] = {"file": os.path.abspath(pw_path), "added": added, "differ": differ}
tmp = st_path + ".tmp"
with open(tmp, "w") as f:
    json.dump(st, f, indent=1, sort_keys=True)
os.replace(tmp, st_path)
print(json.dumps({"added": added, "from_pool_entries": from_pool, "missing": missing, "differ": differ, "T2pub_with_s_P": sum(1 for k in s if k.startswith("T2pub"))}))
