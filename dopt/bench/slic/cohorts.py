"""Cohort table of the released slic-data task sets (reads extra_info, the field the code uses).
usage: python cohorts.py <slic-data dir>"""
import collections
import json
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])


def load(rel):
    df = pd.read_parquet(root / rel)
    ek = df["extra_info"].apply(lambda e: e["env_kwargs"])
    out = pd.DataFrame({
        "task_id": df["extra_info"].apply(lambda e: e.get("task_id")),
        "split": df["extra_info"].apply(lambda e: e.get("split")),
        "start_class": df["extra_info"].apply(lambda e: e.get("initial_state_class")),
        "goal_level": df["extra_info"].apply(lambda e: e.get("goal_level")),
        "topology": ek.apply(lambda k: k["topology"]),
        "kind": ek.apply(lambda k: (k["task_data"].get("metadata") or {}).get("circuit_kind")),
    })
    for c in ("held_out",):
        if c in df.columns:
            out[c] = df[c]
    return out


files = ["standard/train.parquet", "standard/validation.parquet", "standard/test_iid.parquet", "standard/test_ood.parquet"]
files += [f"nodes/{s}_{n}.parquet" for s in ("validation", "test_ood") for n in ("22nm", "32nm", "45nm", "90nm", "130nm")]
files += ["hard/test_iid.parquet", "hard/test_ood.parquet", "diverse_goal/test_iid.parquet", "diverse_goal/test_ood.parquet"]
T = {f: load(f) for f in files}

print(f"{'file':34s} {'rows':>5s} {'topo':>4s} {'per-topology counts':28s} {'simple/complex rows':22s} {'start valid/invalid':20s} held_out")
for f, d in T.items():
    per = collections.Counter(d["topology"])
    cnt = collections.Counter(per.values())
    kinds = collections.Counter("simple" if k == "simple" else "complex" for k in d["kind"])
    sc = collections.Counter(d["start_class"])
    ho = collections.Counter(d["held_out"]) if "held_out" in d else {}
    print(f"{f:34s} {len(d):5d} {len(per):4d} {str(dict(sorted(cnt.items()))):28s} {str(dict(kinds)):22s} "
          f"{str(dict(sc)):20s} {dict(ho)}")

iid, ood, val = T["standard/test_iid.parquet"], T["standard/test_ood.parquet"], T["standard/validation.parquet"]
print("\nIID topologies with 40 tasks:", [t for t, c in collections.Counter(iid["topology"]).items() if c != 24])
print("held-out (test_ood) topologies:")
for t, c in sorted(collections.Counter(ood["topology"]).items()):
    print(f"  {t:70s} {c:3d}  kind={ood[ood.topology == t]['kind'].iloc[0]}")
print("train/test_iid topology sets equal:", set(T["standard/train.parquet"]["topology"]) == set(iid["topology"]))
print("test_ood topologies absent from train:", not (set(ood["topology"]) & set(T["standard/train.parquet"]["topology"])))
print("validation task ids subset of test_iid:", set(val["task_id"]) <= set(iid["task_id"]),
      "| validation == first 12 per topology of test_iid:",
      set(val["task_id"]) == set(iid.groupby("topology").head(12)["task_id"]))
for n in ("22nm", "32nm", "45nm", "90nm", "130nm"):
    v, o = T[f"nodes/validation_{n}.parquet"], T[f"nodes/test_ood_{n}.parquet"]
    print(f"nodes {n}: validation task ids == standard validation: {set(v['task_id']) == set(val['task_id'])}; "
          f"test_ood task ids == standard test_ood: {set(o['task_id']) == set(ood['task_id'])}")
print("IID topologies:")
for t, c in sorted(collections.Counter(iid["topology"]).items()):
    print(f"  {t:70s} {c:3d}  kind={iid[iid.topology == t]['kind'].iloc[0]}")
