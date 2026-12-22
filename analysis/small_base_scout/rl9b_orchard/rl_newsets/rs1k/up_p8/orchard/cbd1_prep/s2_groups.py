"""cbd1 Stream 2, step 1 (veRL python: reads torch rollout caches). The stored rollout caches of the M_RL lineage's last
RL updates, $R9/{mfr1,cbr1}/rollout_cache/gpg_step8.pt (every row of update 8 with its extra_fields; the only stored
per-session returns G+ of those runs), give one record per sibling group (one prefix draw, 8 sessions):
  {run, step, uid, family, phase0, stratum, prefix_id, sessions: [{sess, Gp, D, pv, think_tokens, think_end}], logs}
logs = the session logs rollouts_gpg/step<step>/<uid>__s<sess>.jsonl. Anchor rows and pad rows are left out.
usage: python s2_groups.py OUT.json RUN_DIR [RUN_DIR ...]      (most recent run first)
"""
import json
import os
import sys
from collections import defaultdict

import torch


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    recs = []
    for rd in runs:
        p = os.path.join(rd, "rollout_cache", "gpg_step8.pt")
        b = torch.load(p, weights_only=False, map_location="cpu")
        step = int(b.get("global_steps") or 8)
        g = defaultdict(dict)
        meta = {}
        for k, r in zip(b["keys"], b["rows"]):
            ef = r["extra_fields"]
            ef = ef.data if hasattr(ef, "data") else ef
            d = ef.get("dopt") or {}
            uid = str(r.get("uid"))
            if uid.startswith("pad") or d.get("kl_anchor") or d.get("phase0") == "anchor":
                continue
            sess = int(r.get("session_id"))
            meta[uid] = {"family": d.get("family_id"), "phase0": d.get("phase0"), "stratum": d.get("stratum"),
                         "prefix_id": d.get("prefix_id"), "tree": bool(d.get("tree"))}
            if int(d.get("j", -1)) == 0:
                g[uid][sess] = {"sess": sess, "Gp": d.get("Gp"), "D": d.get("D"), "pv": d.get("pv"),
                                "think_tokens": d.get("think_tokens"), "think_end": d.get("think_end")}
        sd = os.path.join(rd, "rollouts_gpg", f"step{step:05d}")
        for uid, ss in g.items():
            sl = [ss[s] for s in sorted(ss)]
            logs = {s["sess"]: os.path.join(sd, f"{uid}__s{s['sess']}.jsonl") for s in sl}
            recs.append({"run": os.path.basename(rd.rstrip("/")), "step": step, "uid": uid, **meta[uid],
                         "sessions": sl, "logs": {str(k): v for k, v in logs.items() if os.path.exists(v)}})
        print(rd, "groups", len(g), flush=True)
    json.dump({"groups": recs}, open(out, "w"))
    c = defaultdict(int)
    for r in recs:
        c[(r["run"], r["family"], r["phase0"], r["tree"])] += 1
    for k, v in sorted(c.items(), key=str):
        print(k, v)


if __name__ == "__main__":
    main()
