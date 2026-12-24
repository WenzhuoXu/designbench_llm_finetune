"""sampler_lora.py (mpr1, 12-24): what the rollout sampler holds of the LoRA adapter when veRL syncs it as an adapter (model.lora.merge
false: the start's bf16 weights stay as they are, vLLM adds alpha/r * B (A x) in every target layer, as the trainer's PEFT forward does).

WorkerExtension   engine_kwargs.vllm.worker_extension_cls. veRL's own extension; after an adapter sync it activates the adapter (vLLM
                  does this at the first request) and writes the GPU slots to $DOPT_B1_SLOTS/slots_<pid>.safetensors.
carried(...)      share of dW = alpha/r * B A those slots carry along dW, <S, dW> / |dW|^2, and the rest |S - dW|^2 / |dW|^2, over all
                  target modules, from r x r Gram matrices (no full-size product). 1 and about 0 on an exact path."""
import glob
import json
import os
import re

import torch

PACK = {"in_proj_qkvz": ["in_proj_qkv", "in_proj_z"], "in_proj_ba": ["in_proj_b", "in_proj_a"], "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"]}
KEY = re.compile(r"layers\.(\d+)\.(?:.*\.)?([a-z_]+)$")


def dump_slots(worker, path, index=0):
    from safetensors.torch import save_file
    out = {}
    for n, m in worker.model_runner.model.named_modules():
        if "visual" in n or not hasattr(m, "lora_a_stacked") or not KEY.search(n):
            continue
        for i, (a, b) in enumerate(zip(m.lora_a_stacked, m.lora_b_stacked)):
            out[f"{n}|{i}|A"] = a[index].squeeze(0).detach().cpu().contiguous().clone()
            out[f"{n}|{i}|B"] = b[index].squeeze(0).detach().cpu().contiguous().clone()
    save_file(out, path + ".tmp")
    os.replace(path + ".tmp", path)
    return len(out)


def activate(worker, lora_id):
    worker.model_runner.lora_manager._adapter_manager.activate_adapter(lora_id)


try:
    from verl.workers.rollout.vllm_rollout.utils import VLLM_LORA_INT_ID, vLLMColocateWorkerExtension

    class WorkerExtension(vLLMColocateWorkerExtension):
        def update_weights_from_ipc(self, peft_config=None, base_sync_done=False, use_shm=False):
            super().update_weights_from_ipc(peft_config=peft_config, base_sync_done=base_sync_done, use_shm=use_shm)
            d = os.environ.get("DOPT_B1_SLOTS")
            if peft_config and base_sync_done and d:
                activate(self, VLLM_LORA_INT_ID)
                os.makedirs(d, exist_ok=True)
                dump_slots(self, f"{d}/slots_{os.getpid()}.safetensors")
except ImportError:                                                     # the harness python has no vLLM
    pass


def ref_from_ckpt(actor):
    """{(layer, leaf): (A, B)} in fp32 with alpha/r in B, from a veRL FSDP2 LoRA-only checkpoint (as convert_verl_lora.py)."""
    W = int(json.load(open(f"{actor}/fsdp_config.json"))["world_size"])
    meta = json.load(open(f"{actor}/lora_train_meta.json"))
    parts = [torch.load(f"{actor}/model_world_size_{W}_rank_{r}.pt", map_location="cpu", weights_only=False) for r in range(W)]
    t = {}
    for k in parts[0]:
        if "lora_" in k:
            v = parts[0][k]
            t[k] = torch.cat([p[k]._local_tensor for p in parts], 0) if hasattr(v, "_local_tensor") else v
    return _ref(t, float(meta["lora_alpha"]) / int(meta["r"]))


def ref_from_adapter(d):
    from safetensors.torch import load_file
    c = json.load(open(f"{d}/adapter_config.json"))
    return _ref(load_file(f"{d}/adapter_model.safetensors"), float(c["lora_alpha"]) / int(c["r"]))


def _ref(t, scale):
    o = {}
    for k, v in t.items():
        m = re.search(r"^(.*)\.lora_([AB])(?:\.default)?\.weight$", k)
        g = KEY.search(m.group(1))
        o.setdefault((int(g.group(1)), g.group(2)), {})[m.group(2)] = v.double() * (scale if m.group(2) == "B" else 1.0)
    return {k: (v["A"], v["B"]) for k, v in o.items()}


def carried(ref, slot_file):
    from safetensors.torch import load_file
    t = load_file(slot_file)
    mods = {}
    for k in t:
        n, i, s = k.split("|")
        mods.setdefault(n, {}).setdefault(int(i), {})[s] = t[k].double()
    x = d2 = s2 = 0.0
    seen = set()
    for n, sl in mods.items():
        g = KEY.search(n)
        L, leaf = int(g.group(1)), g.group(2)
        i = 0
        for name in PACK.get(leaf, [leaf]):
            if (L, name) not in ref:
                break
            A, B = ref[(L, name)]
            row = 0
            while row < B.shape[0]:                                     # qkv covers three slots of the four-slot layer
                As, Bs = sl[i]["A"], sl[i]["B"]
                b = B[row:row + Bs.shape[0]]
                x += float(((Bs[:, :A.shape[0]].T @ b) * (As[:A.shape[0]] @ A.T)).sum()) if Bs.shape[1] >= A.shape[0] else 0.0
                s2 += float(((Bs.T @ Bs) * (As @ As.T)).sum())
                d2 += float(((b.T @ b) * (A @ A.T)).sum())
                row += Bs.shape[0]
                i += 1
            assert row == B.shape[0], (n, name, row, tuple(B.shape))
            seen.add((L, name))
    miss = sorted(set(ref) - seen)
    assert not miss, f"{len(miss)} target modules without a sampler slot, e.g. {miss[:3]}"
    return {"modules": len(seen), "dW2": d2, "carried": x / d2 if d2 else None, "rest": (s2 - 2 * x + d2) / d2 if d2 else None}


def carried_all(ref, slots, since=0.0):
    r = [carried(ref, f) for f in sorted(glob.glob(f"{slots}/slots_*.safetensors")) if os.path.getmtime(f) >= since]
    return {"replicas": len(r), "carried_min": min(q["carried"] for q in r), "rest_max": max(q["rest"] for q in r)} if r and r[0]["dW2"] else {"replicas": len(r)}
