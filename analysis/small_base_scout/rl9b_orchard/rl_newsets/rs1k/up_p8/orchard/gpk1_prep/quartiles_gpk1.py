"""gpk1: quartiles per family of fcr1g17's own unguided replies (STAGE14_GEMINI.md gate amendment 4), from stored records.
Source: the update-1 rollouts of sgo1 and sgo1L (rollouts_sgo/step00001), which merged_fcr1g17 wrote with a fresh LoRA before
any optimizer step (both runs start there): the learner's first decision of each session (t == the branch decision, j = 0),
families T4 and T1pub, training problems, the RL sampler (T 1.0, top-p .95, top-k 20, presence penalty 1.5).
Measures: textmet.measures (tok, rep, bullets, fc_share, moves). Native likelihood is not in these records (the stored
log-probs are the penalised sampler's); build_bridges.py takes its q25 from fcr1g17's unguided replies scored on their
prompts.
usage: python quartiles_gpk1.py TOKENIZER OUT_JSON
"""
import glob
import json
import os
import sys

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import textmet as TM  # noqa: E402

R9 = "/project/community/wxu2/dopt_b1_9b"
tok = AutoTokenizer.from_pretrained(sys.argv[1])
rows = []
for run in ("sgo1", "sgo1L"):
    for f in sorted(glob.glob(f"{R9}/{run}/rollouts_sgo/step00001/*.jsonl")):
        try:
            L = [json.loads(l) for l in open(f, encoding="utf-8")]
        except Exception:                                       # noqa: BLE001
            continue
        h = L[0]
        br = h.get("branch") or {}
        fam = TM.fam_of(str(h.get("problem_id")))
        if not br or fam not in ("T4", "T1pub") or h.get("split") != "train":
            continue
        at = int(br.get("at_decision", 0))
        for x in L:
            rp = x.get("reply") or {}
            if x.get("type") != "decision" or int(x.get("t", -1)) != at or not isinstance(rp, dict) or not rp.get("reasoning"):
                continue
            m = TM.measures(tok, fam, rp["reasoning"])
            rows.append({"run": run, "fam": fam, "problem_id": h["problem_id"], "file": os.path.basename(f),
                         "think_end": rp.get("think_end"), **m})
out = {"source": "sgo1 + sgo1L rollouts_sgo/step00001, j = 0 learner replies", "families": {}}
for fam in ("T4", "T1pub"):
    R = [r for r in rows if r["fam"] == fam]
    q = {}
    for k in TM.KEYS:
        v = np.array([r[k] for r in R], dtype=float)
        q[k] = {"q25": float(np.quantile(v, .25)), "median": float(np.quantile(v, .5)), "q75": float(np.quantile(v, .75)),
                "mean": float(v.mean())}
    out["families"][fam] = {"n": len(R), "problems": len({r["problem_id"] for r in R}),
                            "closed": sum(r["think_end"] == "closed" for r in R),
                            "budget": sum(r["think_end"] == "budget" for r in R), "quartiles": q}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out, indent=1))
