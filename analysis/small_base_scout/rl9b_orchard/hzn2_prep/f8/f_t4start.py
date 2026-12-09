"""Fact 1 (coordinator, after F2-F7): T4 start designs, train vs held-out, at the source problem files; same for the
better / ordinary / record witness designs. Counts per design: sheets (spreader cells not null), filled regions
(k above the board's own k), sinks, components rotated. Also: generator fields, and whether the held-out
episodes' header design0 equals the problem file's design0."""
import glob
import json
from collections import Counter

from dopt.families import make_env

D = "/project/community/wxu2/dopt/data/families"
S = "/project/community/wxu2/dopt_b1_9b/hzn_split"
FILES = [("v4 train", D + "/v4/T4/train.jsonl"), ("v4 heldout", D + "/v4/T4/heldout.jsonl"),
         ("v4.1 heldout", D + "/v4.1/T4/heldout.jsonl"), ("v4.1 heldout_rev2", D + "/v4.1/T4/heldout_rev2.jsonl"),
         ("v4 snapshot_116", D + "/v4/T4/T4_snapshot_116.jsonl")]


def load(fn):
    return [json.loads(l) for l in open(fn) if l.strip()]


def stats(env, des):
    if not isinstance(des, dict) or "spreader" not in des:
        return None
    k0 = float(env.sp["k_board"])
    sh = [v for v in des["spreader"].values() if v]
    return {"cells": len(des["spreader"]), "sheets": len(sh), "fill": sum(1 for v in des["k"].values() if float(v) > k0 * 1.001),
            "sinks": len(des.get("sinks") or []) if not isinstance(des.get("sinks"), dict) else sum(1 for v in des["sinks"].values() if v),
            "rot": sum(1 for v in des["components"].values() if int(v[2])), "mats": Counter(str(v[0]) for v in sh)}


def summ(xs, key):
    v = sorted(x[key] for x in xs if x is not None)
    if not v:
        return "-"
    return "%s [%s-%s] n%d" % (v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2, v[0], v[-1], len(v))


rows = {}
for name, fn in FILES:
    P = load(fn)
    rows[name] = P
    out = {"start": [], "better": [], "ordinary": []}
    gen = Counter()
    grp = Counter()
    for p in P:
        env = make_env("T4")
        env.load(p)
        out["start"].append(stats(env, p.get("design0")))
        for w in ("better", "ordinary"):
            wv = p.get("witnesses_private", {}).get(w)
            out[w].append(stats(env, wv.get("design")) if isinstance(wv, dict) else None)
        g = p.get("generator", {})
        gen[(g.get("name"), g.get("version"), g.get("start"))] += 1
        grp[p.get("group_id")] += 1
    print("==", name, fn.split("/families/")[1], "n", len(P))
    print("   generator (name, version, start):", dict(gen))
    print("   group_id:", dict(sorted(grp.items())))
    for w in ("start", "better", "ordinary"):
        print("   %-8s sheets %s | filled %s | sinks %s | rotated %s | cells %s | sheet mats %s" % (
            w, summ(out[w], "sheets"), summ(out[w], "fill"), summ(out[w], "sinks"), summ(out[w], "rot"), summ(out[w], "cells"),
            dict(sum((x["mats"] for x in out[w] if x), Counter()))))
    if name != "v4 train":
        print("   per problem (start sheets/fill; better sheets/fill):",
              [(p["problem_id"][-4:], a["sheets"], a["fill"], (b or {}).get("sheets"), (b or {}).get("fill"))
               for p, a, b in zip(P, out["start"], out["better"])])

# design0 equal across the held-out files, and vs the train generator's ids
h4 = {p["problem_id"]: p for p in rows["v4 heldout"]}
h41 = {p["problem_id"]: p for p in rows["v4.1 heldout_rev2"]}
print("held-out ids v4 == v4.1 rev2:", sorted(h4) == sorted(h41),
      "| design0 equal:", sum(json.dumps(h4[k]["design0"], sort_keys=True) == json.dumps(h41[k]["design0"], sort_keys=True) for k in h41 if k in h4), "of", len(h41))
tr_ids = {p["problem_id"] for p in rows["v4 train"]}
snap_ids = {p["problem_id"] for p in rows["v4 snapshot_116"]}
print("held-out ids in snapshot_116:", len(set(h41) & snap_ids), "| train ids in snapshot_116:", len(tr_ids & snap_ids), "| train/held-out overlap:", len(tr_ids & set(h41)))
snap = {p["problem_id"]: p for p in rows["v4 snapshot_116"]}
print("design0 equal snapshot vs heldout_rev2:", sum(json.dumps(snap[k]["design0"], sort_keys=True) == json.dumps(h41[k]["design0"], sort_keys=True) for k in h41 if k in snap),
      "| snapshot vs train:", sum(json.dumps(snap[k]["design0"], sort_keys=True) == json.dumps(p["design0"], sort_keys=True) for k, p in ((p["problem_id"], p) for p in rows["v4 train"]) if k in snap))

# held-out episode headers (cs3 seed 0) vs the problem file
n_eq = n = 0
for fn in glob.glob(S + "/heldout_r3/sft/episodes_T4/cs3_qwen35_9b/*__s0.jsonl"):
    h = json.loads(open(fn).readline())
    pid = h["problem_id"]
    n += 1
    n_eq += json.dumps(h["problem"]["design0"], sort_keys=True) == json.dumps(h41[pid]["design0"], sort_keys=True)
print("cs3 held-out T4 episode headers: design0 == heldout_rev2 design0 in", n_eq, "of", n)
