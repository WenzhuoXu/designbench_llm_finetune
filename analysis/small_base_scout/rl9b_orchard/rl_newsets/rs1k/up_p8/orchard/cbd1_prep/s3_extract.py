"""cbd1 Stream 3, step 1 (veRL python: reads torch files). Every stored replay record tau* of the lineage's RL runs
(<run>/exr1_replay/<rid>.pt: the rows of an admitted own trajectory with G+ > 0, D = 0, written by trainer.py _exr1_save;
pkb1 stored none) of the families T3, T4 and T1pub, as one JSON line: its first row (j = 0, the decision whose prompt the
group's sessions share) with the exact prompt and response token ids, response mask, think length / end, and the
record's G, D, update, uid, session; plus the think lengths of all its rows.
usage: python s3_extract.py OUT.jsonl RUN_DIR [RUN_DIR ...]       (most recent run first)
"""
import glob
import json
import os
import sys

import torch


def _ef(r):
    e = r.get("extra_fields")
    return e.data if hasattr(e, "data") else (e or {})


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    n = 0
    with open(out + ".tmp", "w") as f:
        for rd in runs:
            for p in sorted(glob.glob(os.path.join(rd, "exr1_replay", "*.pt"))):
                try:
                    b = torch.load(p, weights_only=False, map_location="cpu")
                except Exception as e:                      # noqa: BLE001
                    print("unreadable", p, e, flush=True)
                    continue
                rows, keys = b["rows"], b["keys"]
                d0 = _ef(rows[0]).get("dopt") or {}
                fam = d0.get("family_id")
                if fam not in ("T3", "T4", "T1pub"):
                    continue
                k0 = str(keys[0])
                uid, sess, j = k0.rsplit("_", 2)
                r0 = rows[0]
                rec = {"run": os.path.basename(rd.rstrip("/")), "path": p, "G": float(b["G"]), "D": float(b["D"]),
                       "update": int(b["update"]), "uid": str(b.get("uid") or uid), "sess": int(sess), "j": int(j),
                       "family": fam, "phase0": d0.get("phase0"), "stratum": d0.get("stratum"),
                       "prefix_id": d0.get("prefix_id"), "kind": d0.get("kind"), "think_end": d0.get("think_end"),
                       "think_tokens": d0.get("think_tokens"), "node": d0.get("node"), "cls": d0.get("cls"),
                       "rows_think": [[(_ef(r).get("dopt") or {}).get("think_tokens"),
                                       (_ef(r).get("dopt") or {}).get("think_end")] for r in rows],
                       "prompt_ids": [int(x) for x in r0["prompts"].reshape(-1).tolist()],
                       "resp_ids": [int(x) for x in r0["responses"].reshape(-1).tolist()],
                       "resp_mask": [int(x) for x in r0["response_mask"].reshape(-1).tolist()]}
                f.write(json.dumps(rec) + "\n")
                n += 1
            print(rd, "records so far", n, flush=True)
    os.replace(out + ".tmp", out)


if __name__ == "__main__":
    main()
