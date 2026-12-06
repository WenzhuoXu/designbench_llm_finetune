#!/usr/bin/env python3
"""veRL FSDP2 LoRA-only checkpoint (actor/model_world_size_W_rank_*.pt, save_lora_only) -> PEFT adapter dir
(adapter_config.json + adapter_model.safetensors), for the 27B B1 policy's held-out measurement.

Each rank file holds DTensors sharded along dim 0 (placements Shard(0)); rank r's local block is rows
[r*n/W, (r+1)*n/W). The full tensor is the rank blocks concatenated in rank order. Keys lose PEFT's adapter name
(".default"), which is how PEFT saves adapters. r and alpha come from actor/lora_train_meta.json; target modules are
the module names present. Values stay fp32 (what the trainer holds); merge_sft_adapter.py does fp32 W + (alpha/r) B A
and rounds to bf16 once.
  convert_verl_lora.py <actor dir> <out dir> [--base <snapshot>]"""
import argparse, glob, hashlib, json, os, re
import torch
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("actor")
ap.add_argument("out")
ap.add_argument("--base", default="")
a = ap.parse_args()
fsdp = json.load(open(os.path.join(a.actor, "fsdp_config.json")))
W = int(fsdp["world_size"])
meta = json.load(open(os.path.join(a.actor, "lora_train_meta.json")))
files = [os.path.join(a.actor, "model_world_size_%d_rank_%d.pt" % (W, r)) for r in range(W)]
assert all(os.path.exists(f) for f in files), files
parts = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
keys = list(parts[0].keys())
assert all(list(p.keys()) == keys for p in parts), "rank files hold different keys"
out, mods = {}, set()
for k in keys:
    blocks = []
    for p in parts:
        v = p[k]
        if hasattr(v, "_local_tensor"):
            pl = v.placements
            assert len(pl) == 1 and getattr(pl[0], "dim", None) == 0, (k, pl)
            blocks.append(v._local_tensor)
        else:
            blocks.append(v)
    full = torch.cat(blocks, dim=0).contiguous() if hasattr(parts[0][k], "_local_tensor") else blocks[0]
    if hasattr(parts[0][k], "shape"):
        assert tuple(full.shape) == tuple(parts[0][k].shape), (k, full.shape, parts[0][k].shape)
    nk = k.replace(".default.weight", ".weight")
    out[nk] = full.to(torch.float32)
    m = re.search(r"\.([A-Za-z0-9_]+)\.lora_[AB]\.weight$", nk)
    if m:
        mods.add(m.group(1))
os.makedirs(a.out, exist_ok=True)
save_file(out, os.path.join(a.out, "adapter_model.safetensors"))
cfg = {"peft_type": "LORA", "task_type": meta.get("task_type", "CAUSAL_LM"), "r": int(meta["r"]),
       "lora_alpha": int(meta["lora_alpha"]), "lora_dropout": 0.0, "bias": "none", "target_modules": sorted(mods),
       "base_model_name_or_path": a.base or None, "fan_in_fan_out": False, "inference_mode": True,
       "converted_from": os.path.abspath(a.actor)}
json.dump(cfg, open(os.path.join(a.out, "adapter_config.json"), "w"), indent=1)
sha = hashlib.sha1(open(os.path.join(a.out, "adapter_model.safetensors"), "rb").read()).hexdigest()
print("converted %d tensors (%d modules, targets %s), r %d alpha %d -> %s, sha1 %s"
      % (len(out), len(out) // 2, sorted(mods), cfg["r"], cfg["lora_alpha"], a.out, sha))
