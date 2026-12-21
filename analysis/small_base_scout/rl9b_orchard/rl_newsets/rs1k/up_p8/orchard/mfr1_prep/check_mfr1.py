"""mfr1 build check (CPU, Orchard, veRL python): DoptPrefixDataset built from configs/b1_9b_mfr1.yaml's data section with the
archive seed and the T2pub anchor starts, one update's 64 draws tallied by cell, source and archive key (= check_cbr1.py
pool with the mfr1 config). Usage: check_mfr1.py IMPL POOL QUOTAS SEED ANCHOR"""
import os
import sys
from collections import Counter


def pool(impl, poolf, quotas, seed, anchor):
    import yaml
    from omegaconf import OmegaConf
    os.environ.update(DOPT_B1_POOL=os.path.dirname(poolf), DOPT_PKB1_QUOTAS=quotas, DOPT_MFR1_ARCH_SEED=seed, DOPT_MFR1_ANCHOR_POOL=anchor)
    y = yaml.safe_load(open(os.path.join(impl, "configs", "b1_9b_mfr1.yaml")))
    cfg = OmegaConf.create({"data": y["data"]})
    OmegaConf.resolve(cfg)
    from dopt_rl.pool import DoptPrefixDataset
    ds = DoptPrefixDataset([poolf], tokenizer=None, config=cfg.data)
    arch = [e for e in ds.entries if e.get("arch")]
    print("archive entries:", len(arch), dict(Counter(e["arch"].split("|")[0] for e in arch)))
    c = Counter()
    for i in range(64):
        it = ds[i]["extra_info"]
        cell = f"{it['family_id']}|{it['phase']}"
        src = "anchor" if it.get("anchor") else ("replay" if it.get("replay") else ("arch" if it.get("arch") else it.get("source")))
        c[(cell, src, it.get("cls"), it.get("value_fn"), it.get("window"))] += 1
    for k, v in sorted(c.items(), key=str):
        print(v, k)
    print("stats:", {k: v for k, v in ds.stats().items() if "draws" in k or "archive" in k})


if __name__ == "__main__":
    pool(*sys.argv[1:6])
