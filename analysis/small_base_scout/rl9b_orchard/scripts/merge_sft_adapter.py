"""Merge a 9B SFT LoRA adapter (run2/final, run3/final, ...) into the Qwen3.5-9B snapshot, offline, on a CPU node.

9B line, prepared 2026-12-05 for the Orchard 4 x H100 B1 layout (start = merged SFT + fresh LoRA). Scope: method and
data only.

The snapshot's own safetensors shards are rewritten tensor by tensor: every adapter target W (bf16) becomes
    bf16( fp32(W) + (lora_alpha / r) * fp32(B) @ fp32(A) )
and every other tensor (vision tower, embeddings, norms, lm_head, the untargeted linear-attention parameters) is copied
unchanged, under the same keys, shard names and index. No transformers model is built, so the key layout, dtype and
config files are exactly the snapshot's. vLLM and veRL load the merged dir as they load the snapshot. All
non-weight files (config.json, tokenizer files, chat_template.jinja, preprocessor configs, index) are copied
byte for byte. The snapshot has no generation_config.json and none is written. The result serves the SFT policy
up to bf16 rounding of W + dW; measurement served the same delta as a LoRA module.

    python merge_sft_adapter.py --base <snapshot c2022362 dir> --adapter <run dir>/final --out <merged dir>
    python merge_sft_adapter.py ... --dry-run      # key mapping and shapes only (headers; nothing written)

The output dir is built as <out>.tmp and renamed at the end. <out>/MERGE.json records the adapter path, sha1, r,
alpha and scale, the number of merged modules (248 expected for the 9B SFT adapters), the base revision, per-shard
sha1 and the largest |dW| per module kind. Exit codes: 0 done, 2 inputs, 3 key or shape mismatch, 4 output exists.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict


def sha1_file(path, chunk=1 << 24):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Qwen3.5-9B snapshot dir (rev c202236235762e1c871ad0ccb60c8ee5ba337b9a)")
    ap.add_argument("--adapter", required=True, help="PEFT adapter dir (adapter_config.json, adapter_model.safetensors)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-modules", type=int, default=248)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    cfg_p = os.path.join(a.adapter, "adapter_config.json")
    ad_p = os.path.join(a.adapter, "adapter_model.safetensors")
    ix_p = os.path.join(a.base, "model.safetensors.index.json")
    for p in (cfg_p, ad_p, ix_p):
        if not os.path.exists(p):
            print("missing input %s" % p, file=sys.stderr)
            return 2
    if os.path.exists(a.out) and not a.dry_run:
        print("output exists: %s" % a.out, file=sys.stderr)
        return 4
    acfg = json.load(open(cfg_p))
    r, alpha = int(acfg["r"]), float(acfg["lora_alpha"])
    if acfg.get("use_rslora") or acfg.get("use_dora") or acfg.get("rank_pattern") or acfg.get("alpha_pattern") \
            or acfg.get("modules_to_save") or acfg.get("bias", "none") != "none":
        print("adapter config outside plain LoRA (rslora / dora / patterns / modules_to_save / bias): %s" % cfg_p,
              file=sys.stderr)
        return 3
    scale = alpha / r
    wmap = json.load(open(ix_p))["weight_map"]

    # adapter keys: base_model.model.<snapshot module>.lora_{A,B}.weight
    pairs = defaultdict(dict)
    with safe_open(ad_p, framework="pt") as f:
        akeys = list(f.keys())
        for k in akeys:
            m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", k)
            if not m:
                print("unexpected adapter key %s" % k, file=sys.stderr)
                return 3
            pairs[m.group(1) + ".weight"][m.group(2)] = f.get_slice(k).get_shape()
    bad = [k for k, v in pairs.items() if set(v) != {"A", "B"}]
    missing = [k for k in pairs if k not in wmap]
    if bad or missing:
        print("adapter modules without both A and B: %s; not in the snapshot: %s" % (bad[:5], missing[:5]), file=sys.stderr)
        return 3
    if a.expect_modules and len(pairs) != a.expect_modules:
        print("adapter has %d modules, expected %d" % (len(pairs), a.expect_modules), file=sys.stderr)
        return 3
    # shape check against the snapshot headers: W [out, in] = B [out, r] @ A [r, in]
    shards = sorted(set(wmap.values()))
    shapes = {}
    for sh in shards:
        with safe_open(os.path.join(a.base, sh), framework="pt") as f:
            for k in f.keys():
                if k in pairs:
                    shapes[k] = f.get_slice(k).get_shape()
    for k, v in pairs.items():
        A, B, W = v["A"], v["B"], shapes[k]
        if not (A[0] == r and B[1] == r and W[0] == B[0] and W[1] == A[1]):
            print("shape mismatch %s: W %s, A %s, B %s, r %d" % (k, W, A, B, r), file=sys.stderr)
            return 3
    kinds = defaultdict(int)
    for k in pairs:
        kinds[re.sub(r"layers\.\d+\.", "layers.N.", k)] += 1
    print("adapter %s: %d modules (r %d, alpha %g, scale %g) map onto %d snapshot keys in %d shards" % (
        a.adapter, len(pairs), r, alpha, scale, len(pairs), len(shards)))
    for k, n in sorted(kinds.items()):
        print("  %3d  %s" % (n, k))
    if a.dry_run:
        return 0

    t0 = time.time()
    tmp = a.out.rstrip("/") + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    adapter = {}
    with safe_open(ad_p, framework="pt") as f:
        for k in akeys:
            adapter[k] = f.get_tensor(k).to(torch.float32)
    stats = defaultdict(float)
    merged = 0
    shard_sha = {}
    for sh in shards:
        out_t = {}
        with safe_open(os.path.join(a.base, sh), framework="pt") as f:
            meta = f.metadata() or {"format": "pt"}
            for k in f.keys():
                w = f.get_tensor(k)
                if k in pairs:
                    mod = k[: -len(".weight")]
                    A = adapter["base_model.model.%s.lora_A.weight" % mod]
                    B = adapter["base_model.model.%s.lora_B.weight" % mod]
                    dw = (B @ A) * scale
                    kind = re.sub(r"layers\.\d+\.", "layers.N.", k)
                    stats[kind] = max(stats[kind], float(dw.abs().max()))
                    w = (w.to(torch.float32) + dw).to(w.dtype)
                    merged += 1
                out_t[k] = w.contiguous()
        save_file(out_t, os.path.join(tmp, sh), metadata=meta)
        shard_sha[sh] = sha1_file(os.path.join(tmp, sh))
        print("%s: %d tensors written (%.0f s)" % (sh, len(out_t), time.time() - t0), flush=True)
        del out_t
    if merged != len(pairs):
        print("merged %d of %d modules" % (merged, len(pairs)), file=sys.stderr)
        return 3
    copied = []
    for name in sorted(os.listdir(a.base)):
        src = os.path.join(a.base, name)
        if name in shards or not os.path.isfile(src):
            continue
        shutil.copyfile(src, os.path.join(tmp, name))          # follows HF-cache symlinks to the blob
        copied.append(name)
    rev = os.path.basename(os.path.normpath(a.base))
    rec = {"base": os.path.abspath(a.base), "base_revision": rev,
           "adapter": os.path.abspath(a.adapter), "adapter_sha1": sha1_file(ad_p),
           "r": r, "lora_alpha": alpha, "scale": scale, "modules_merged": merged,
           "module_kinds": dict(kinds), "max_abs_delta": dict(stats), "dtype": "bf16 (as the snapshot)",
           "shards": shard_sha, "copied_files": copied, "generation_config_written": False,
           "seconds": round(time.time() - t0, 1), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(rec, open(os.path.join(tmp, "MERGE.json"), "w"), indent=1)
    os.replace(tmp, a.out)
    print("merged %d modules into %s (%.0f s); MERGE.json written" % (merged, a.out, time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
