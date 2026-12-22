"""cbd1 Gate 4 length cap (SFT_GEMINI.md 3.3 Gate 4, amendment 2): L_cap(f) = min(6,400, L_q75(M_RL, f)), L_q75 = the 75th
percentile of M_RL's own stored valid think lengths on family f. M_RL = merged_fcr1g17 = fcr1 after update 17, so its own
stored replies are the sessions of fcr1 update 18 (rollouts_gpg/step00018, generated with the weights of update 17). A
reply counts when it is the session's own (decisions after the prefix, header.branch.at_decision) and its think closed
naturally (think_end "closed"). The 27B think lengths (amendment 3) are read by cbd_gates.py.
usage: python cbd_lcap.py STEP_DIR OUT.json
"""
import glob
import json
import os
import sys
from collections import defaultdict


def q(v, p):
    v = sorted(v)
    if not v:
        return None
    x = p * (len(v) - 1)
    lo = int(x)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (x - lo)


def main():
    d, out = sys.argv[1], sys.argv[2]
    th = defaultdict(list)
    n_all = defaultdict(int)
    for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        recs = [json.loads(l) for l in open(p) if l.strip()]
        h = recs[0]
        fam = h.get("family")
        a = int((h.get("branch") or {}).get("at_decision") or 0)
        decs = [r for r in recs if r.get("type") == "decision"]
        for r in decs[a:]:
            rp = r.get("reply") or {}
            if rp.get("think_tokens") is None:
                continue
            n_all[fam] += 1
            if rp.get("think_end") == "closed":
                th[fam].append(int(rp["think_tokens"]))
    res = {"source": d, "rule": __doc__.split("usage")[0].strip(), "families": {}}
    for f in sorted(th):
        q75 = q(th[f], 0.75)
        res["families"][f] = {"replies": n_all[f], "valid": len(th[f]), "q50": q(th[f], 0.5), "q75": q75,
                              "L_cap": int(min(6400, int(q75)))}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res["families"], indent=1))


if __name__ == "__main__":
    main()
