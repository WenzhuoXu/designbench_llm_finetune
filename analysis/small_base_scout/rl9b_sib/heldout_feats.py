"""Part 2: the same rule-based decision features on held-out seed-0 episodes (charged calls 1..B), per arm.
  (a) share of decisions with each feature, per arm x family x phase (improve = a feasible incumbent is held
      before the call; repair = none);
  (b) cs3 only: per feature, calls, hit rate and gain. improve: hit = the incumbent objective improves, gain du =
      objective gain / s_P (call_steps.py definition), mean over all calls with the feature and over hits;
      repair: hit = first feasible design.

  PYTHONPATH=<repo_meas>:<this dir> python heldout_feats.py --arm NAME=GLOB ... --verbs sib_effects.json --out PREFIX
"""
import argparse
import collections
import glob
import json
import math

from dopt.replay import read_log
from sibfeat import FamilyScale, NodeBook, decision_features, s_p, isnum
from sib_analyse import feats

UNITS = {"T1": 163.59477120000003, "T2": 91.27993044406315, "T3": 1638.1449011689042, "T4": 9.254956199999999}


def episode_calls(recs):
    h = recs[0]
    p = h["problem"]
    fam = h["problem_id"].split("_")[0]
    B = int(h["budget_B"])
    sc = FamilyScale(fam, p)
    book = NodeBook(p)
    sP = s_p(p, UNITS[fam])
    sign = 1.0 if book.dir == "min" else -1.0
    for r in recs:
        if r.get("type") == "supplied" and r.get("node") and r["node"].get("result"):
            book.add(r["node"])
    out = []
    prev = None
    c = 0
    for r in recs:
        if r.get("type") != "decision":
            continue
        o = r.get("outcome") or {}
        f = decision_features(fam, sc, book, r, prev)
        inc0 = book.inc_obj
        n = r.get("node")
        if n and n.get("result") is not None and o.get("kind") in ("solve", "divergence", "archive"):
            book.add(n)
        prev = r
        if not o.get("charged"):
            continue
        c += 1
        if c > B:
            break
        inc1 = book.inc_obj
        ev = {"c": c, "fam": fam, "phase": "improve" if inc0 is not None else "repair", "feat": f}
        if inc0 is None:
            ev["hit"] = int(inc1 is not None)
            ev["du"] = None
        else:
            g = sign * (inc0 - inc1) / sP
            ev["hit"] = int(g > 0)
            ev["du"] = g
        out.append(ev)
    return h["problem_id"], fam, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--verbs", required=True)
    ap.add_argument("--ref", default="cs3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    verbs_keep = json.load(open(a.verbs))["verbs_keep"]
    res = {"freq": {}, "cs3": {}, "n": {}}
    for s in a.arm:
        name, pat = s.split("=", 1)
        seen = set()
        evs = []
        for path in sorted(glob.glob(pat)):
            for recs in read_log(path):
                foot = recs[-1]
                if foot.get("type") != "footer" or foot.get("failed"):
                    continue
                pid, fam, ev = episode_calls(recs)
                if pid in seen:
                    continue
                seen.add(pid)
                for e in ev:
                    e["_f"] = feats({"feat": e["feat"]}, verbs_keep[fam])
                evs += ev
        res["n"][name] = {"episodes": len(seen), "calls": len(evs)}
        fr = collections.defaultdict(lambda: collections.defaultdict(list))
        for e in evs:
            for ph in (e["phase"], "all"):
                for k, v in e["_f"].items():
                    if v is not None:
                        fr[f"{e['fam']}|{ph}"][k].append(v)
                fr[f"{e['fam']}|{ph}"]["_calls"].append(1)
        res["freq"][name] = {cell: {k: (sum(v) / len(v) if k != "_calls" else len(v)) for k, v in d.items()}
                             for cell, d in fr.items()}
        if name == a.ref:
            st = collections.defaultdict(lambda: collections.defaultdict(list))
            for e in evs:
                for k, v in e["_f"].items():
                    if v is None or k in ("log_think", "n_prims", "log_step", "log_nchg"):
                        continue
                    st[f"{e['fam']}|{e['phase']}"][(k, int(v))].append(e)
            out = {}
            for cell, d in st.items():
                out[cell] = {}
                for (k, v), es in d.items():
                    hits = [x for x in es if x["hit"]]
                    du = [x["du"] for x in es if x["du"] is not None]
                    duh = [x["du"] for x in hits if x["du"] is not None]
                    out[cell][f"{k}={v}"] = {"calls": len(es), "hit": len(hits) / len(es),
                                             "du_mean": sum(du) / len(du) if du else None,
                                             "du_hit_mean": sum(duh) / len(duh) if duh else None}
            res["cs3"] = out
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(res["n"]))


if __name__ == "__main__":
    main()
