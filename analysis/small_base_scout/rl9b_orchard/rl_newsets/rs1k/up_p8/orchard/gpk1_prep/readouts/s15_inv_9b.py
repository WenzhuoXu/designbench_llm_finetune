"""s15_inv_9b.py R9 OUT.json : stage 15 inventory item 6, stored 9B training sessions of fcr1 and later stages (stdlib).
Every session record <run>/rollouts_*/step*/defer/*.json: family, cell (improve when d0 holds pk), Gp, D as stored; the window's
bad turns (refused, malformed, divergence, think budget reached) from the last n_dec decisions of the session's own log.
gain = Gp > 0 and D = 0; clean = gain and no bad turn. First-update sessions of a stage that starts at merged_fcr1g17 and
fcr1's update 18 are the ones whose writer is fcr1g17 itself ("g17")."""
import collections
import glob
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

R9 = sys.argv[1]
RUNS = ["exr1", "fcr1", "cbr1", "mfr1", "cbd1e", "sgo1", "sgo1L", "gpk1", "gpk1c2", "gpk1g"]
WR = {"fcr1": 18, "cbr1": 1, "mfr1": 1, "sgo1": 1, "sgo1L": 1, "gpk1": 1, "gpk1c2": 1, "gpk1g": 1}


def one(p):
    try:
        d = json.load(open(p))
    except Exception:                                       # noqa: BLE001
        return p, None
    se, d0 = d.get("session") or {}, d.get("d0") or {}
    fam = se.get("family_id")
    if fam not in ("T3", "T2pub"):
        return p, {"fam": fam}
    n = int((d.get("rei") or {}).get("n_dec") or 0)
    r = {"fam": fam, "cell": fam + ("|improve" if "pk" in d0 else "|repair"), "Gp": d0.get("Gp"), "D": d0.get("D"), "n": n,
         "pid": se.get("problem_id"), "pfx": se.get("from_prefix")}
    if r["Gp"] is not None and float(r["Gp"]) > 0 and not float(r["D"] or 0) != 0:
        lg = p.replace("/defer/", "/")[:-5] + ".jsonl"
        try:
            dec = [x for x in map(json.loads, open(lg)) if x.get("type") == "decision"][-n:] if n else []
            r["bad"] = sum(x["outcome"]["kind"] in ("refused", "malformed", "divergence") or
                           (x.get("reply") or {}).get("think_end") == "budget" for x in dec)
        except Exception as e:                              # noqa: BLE001
            r["bad"] = None
    return p, r


T, PR, other = collections.defaultdict(collections.Counter), collections.defaultdict(set), collections.Counter()
for run in RUNS:
    files = sorted(glob.glob(f"{R9}/{run}/rollouts_*/step*/defer/*.json"))
    other[run + " session records"] = len(files)
    with ThreadPoolExecutor(16) as ex:
        for p, r in ex.map(one, files):
            if r is None:
                other[run + " unreadable"] += 1
                continue
            if "cell" not in r:
                other[f"{run} {r['fam']}"] += 1
                continue
            st = int(re.search(r"step(\d+)", p).group(1))
            for k in [(run, "all", r["cell"])] + ([(run, "g17", r["cell"])] if WR.get(run) == st else []):
                c = T[k]
                c["sessions"] += 1
                c["decisions"] += r["n"]
                if "bad" in r:
                    c["gain"] += 1
                    c["gain_decisions"] += r["n"]
                    c["unread"] += r["bad"] is None
                    if r["bad"] == 0:
                        c["clean"] += 1
                        c["clean_decisions"] += r["n"]
                        PR[k].add(r["pid"])
                        PR[k + ("s",)].add(r["pfx"])
out = [dict(run=k[0], writer=k[1], cell=k[2], clean_problems=len(PR[k]), clean_starts=len(PR[k + ("s",)]), **v) for k, v in sorted(T.items())]
json.dump({"rows": out, "other": other}, open(sys.argv[2], "w"), indent=1)
for o in out:
    print(json.dumps(o))
print(json.dumps(other))
