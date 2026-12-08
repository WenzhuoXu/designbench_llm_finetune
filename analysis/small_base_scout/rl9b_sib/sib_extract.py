"""Per sibling (one rollout session): features of the branch decision + call rewards (dopt_rl/reward.py formulas,
same code as ~/b1_readout_r2/readout.py). Read-only on the run dirs; writes one JSON line per session.

  python3 sib_extract.py RUN_DIR LABEL OUT.jsonl [STEP_MIN STEP_MAX]
Only step dirs holding the full batch (the most common file count over the run) are read.
"""
import collections
import glob
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sibfeat import (GAMMA, FamilyScale, NodeBook, decision_features, held, s_p)  # noqa: E402

POOL = "/project/community/wxu2/dopt_b1_9b/pool_v1_9b"
UNITS = json.load(open(os.path.join(POOL, "family_units.json")))
C_P, C_F, C_O = 0.5, 0.5, 1.0


def one(args):
    path, label = args
    try:
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    except Exception as e:  # noqa: BLE001
        return {"err": str(e), "path": path}
    h = recs[0]
    p = h["problem"]
    fam = h["family"][:2]
    br = h.get("branch") or {}
    at = int(br.get("at_decision", 0))
    direction = (p.get("objective") or {}).get("direction", "min")
    n_c = len(p.get("constraints") or [])
    decs = [r for r in recs if r.get("type") == "decision"]
    if at >= len(decs):
        return {"err": "no branch decision", "path": path}
    sc = FamilyScale(fam, p)
    book = NodeBook(p)
    nodes = []
    for r in recs:
        if r.get("type") == "supplied" and r.get("node") and r["node"].get("result"):
            book.add(r["node"])
            nodes.append(r["node"])
    for d in decs[:at]:
        n = d.get("node")
        if n and n.get("result"):
            book.add(n)
            nodes.append(n)
    if not nodes:
        return {"err": "no nodes", "path": path}
    feat = decision_features(fam, sc, book, decs[at], decs[at - 1] if at >= 1 else None)
    unit = UNITS.get(fam, UNITS.get(h["family"]))
    sP = s_p(p, unit)
    f0, v0 = held(nodes, direction, n_c)
    phase0 = "improve" if f0 else "repair"
    rs, cs = [], []
    bf, bv = f0, v0
    c = 0
    for d in decs[at:]:
        n = d.get("node")
        if n and n.get("result"):
            nodes.append(n)
        af, av = held(nodes, direction, n_c)
        if not bf:
            r = (C_P * bv + C_F) if af else C_P * max(0.0, bv - av)
        elif phase0 == "repair":
            r = 0.0
        else:
            g = (bv - av) if direction == "min" else (av - bv)
            r = C_O * max(0.0, g) / sP
        rs.append(r)
        cs.append(c)
        if (d.get("outcome") or {}).get("charged"):
            c += 1
        bf, bv = af, av
    R = sum(GAMMA ** ci * ri for ci, ri in zip(cs, rs))
    step = int(os.path.basename(os.path.dirname(path))[4:])
    base = os.path.basename(path)
    return {"run": label, "step": step, "uid": base.split("__s")[0], "sib": base.split("__s")[1].split(".")[0],
            "family": fam, "problem": h["problem_id"], "start": f"{br.get('from_episode')}@{at}", "at": at,
            "phase0": phase0, "r1": rs[0], "R": R, "n_dec": len(rs), "feat": feat, "Lc_src": sc.Lc_src}


def main():
    run, label, out = sys.argv[1], sys.argv[2], sys.argv[3]
    lo = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    hi = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9
    dirs = sorted(glob.glob(os.path.join(run, "rollouts_gpg", "step*")))
    counts = {d: len(glob.glob(os.path.join(d, "*.jsonl"))) for d in dirs}
    full = collections.Counter(counts.values()).most_common(1)[0][0]
    use = [d for d in dirs if counts[d] == full and lo <= int(os.path.basename(d)[4:]) <= hi]
    files = [(f, label) for d in use for f in sorted(glob.glob(os.path.join(d, "*.jsonl")))]
    with Pool(3) as pl:
        res = pl.map(one, files, chunksize=16)
    with open(out + ".tmp", "w") as fo:
        for o in res:
            fo.write(json.dumps(o) + "\n")
    os.replace(out + ".tmp", out)
    errs = [o for o in res if "err" in o]
    print(json.dumps({"run": run, "label": label, "steps": [os.path.basename(d) for d in use][:1] +
                      [os.path.basename(d) for d in use][-1:], "n_steps": len(use), "batch": full,
                      "skipped": {os.path.basename(d): counts[d] for d in dirs if d not in use},
                      "files": len(files), "errors": len(errs), "err_examples": errs[:3]}))


if __name__ == "__main__":
    main()
