"""cbd1 amendment 11.3: W_q50(M_RL, f) = the median word count of the same stored valid M_RL replies that L_cap was read
from (cbd_lcap.py: fcr1 rollouts_gpg/step00018, decisions after the branch point, think_end "closed"); words = whitespace
split of the reply's think text. Writes LCAP.json's families with W_q50 (and the reply count) added.
usage: python cbd_wq50.py LCAP.json OUT.json
"""
import glob
import json
import os
import statistics
import sys
from collections import defaultdict


def main():
    lc = json.load(open(sys.argv[1]))
    d = lc["source"]
    w = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        recs = [json.loads(l) for l in open(p) if l.strip()]
        h = recs[0]
        fam = h.get("family")
        a = int((h.get("branch") or {}).get("at_decision") or 0)
        for r in [r for r in recs if r.get("type") == "decision"][a:]:
            rp = r.get("reply") or {}
            if rp.get("think_tokens") is None or rp.get("think_end") != "closed":
                continue
            w[fam].append(len((rp.get("reasoning") or "").split()))
    out = {"source": d, "rule": __doc__.split("usage")[0].strip(), "families": {}}
    for f, v in lc["families"].items():
        assert len(w[f]) == v["valid"], (f, len(w[f]), v["valid"])
        out["families"][f] = dict(v, W_q50=statistics.median(w[f]), W_n=len(w[f]))
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(json.dumps(out["families"], indent=1))


if __name__ == "__main__":
    main()
