"""spec_merge.py ADAPTER_DIR START_DIR: MERGE.json as the measurement client reads it (adapter sha1, r, alpha); no weights are merged."""
import hashlib
import json
import sys

from safetensors import safe_open

ad, start = sys.argv[1:3]
c = json.load(open(ad + "/adapter_config.json"))
n = len(list(safe_open(ad + "/adapter_model.safetensors", "pt").keys()))
assert n == 496 and int(c["r"]) == 64, (n, c["r"])
print(json.dumps({"base": start, "adapter": ad, "adapter_sha1": hashlib.sha1(open(ad + "/adapter_model.safetensors", "rb").read()).hexdigest(),
                  "r": c["r"], "lora_alpha": c["lora_alpha"], "merged": False}))
