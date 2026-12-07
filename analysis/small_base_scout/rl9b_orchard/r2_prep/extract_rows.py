"""Dump the per-row reward fields of a B1 rollout cache / branch-row file (torch blob with keys + rows) as JSONL.
Fields = those dopt_rl/trainer.py::_row_table reads. CPU only, read only on the input."""
import json
import sys

import torch


def unwrap(v):
    v = getattr(v, "data", v)
    return v if isinstance(v, dict) else {}


src, out = sys.argv[1], sys.argv[2]
blob = torch.load(src, weights_only=False, map_location="cpu")
keys, rows = blob["keys"], blob["rows"]
with open(out, "w") as fh:
    for k, row in zip(keys, rows):
        e = unwrap(row.get("extra_fields"))
        d = e.get("dopt") or {}
        rei = e.get("reward_extra_info") or {}
        uid, s, jj = k.rsplit("_", 2)
        fh.write(json.dumps({"key": k, "uid": uid, "sess": int(s), "j": int(d.get("j", jj)), "c": int(d.get("c", 0)),
                             "r": float(d.get("r", 0.0)), "u": float(d.get("u", 0.0)),
                             "R": float(rei.get("R", 0.0)), "G": float(rei.get("G", 0.0)),
                             "family_id": d.get("family_id"), "phase0": d.get("phase0"),
                             "think_end": d.get("think_end"), "kind": d.get("kind")}) + "\n")
print(src, "->", out, len(keys), "rows; global_steps", blob.get("global_steps"), "created", blob.get("created"))
