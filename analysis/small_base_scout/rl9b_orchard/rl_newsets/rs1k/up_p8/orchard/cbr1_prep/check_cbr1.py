"""cbr1 build check (CPU, Orchard). Two modes:
  value  (bundle python, PYTHONPATH=<harness_rs1>:<impl_cbr1>, T3 kit env): stored fcr1 T3|improve windows re-valued by
         pkval.cbr1_t3_value next to their stored fcr1 value (defer json d0.pk), and the harness early stop / regime
         archive rule (harness_worker._cbr1_step / _cbr1_arch) replayed on the window's decisions;
  pool   (veRL python): DoptPrefixDataset built from configs/b1_9b_cbr1.yaml's data section with the archive seed, one
         update's 64 draws tallied by cell, source and archive key.
Usage: check_cbr1.py value RUN_DIR N | check_cbr1.py pool IMPL POOL QUOTAS SEED"""
import glob
import json
import os
import sys
from collections import Counter


def value(run, n):
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.replay import read_log
    from dopt_rl import pkval, harness_worker as hw
    files = sorted(glob.glob(os.path.join(run, "rollouts_gpg", "step0000[1-3]", "defer", "*.json")))
    done, rows = 0, []
    for dp in files:
        d = json.load(open(dp))
        s = d.get("session") or {}
        if s.get("family_id") != "T3" or not (d.get("d0") or {}).get("pk"):
            continue
        recs = [dict(r) for r in read_log(s["log"])[0]]
        dec = [i for i, r in enumerate(recs) if r.get("type") == "decision"]
        nd = int(d["rei"]["n_dec"])
        env = make_env(recs[0]["family"])
        k0 = len(dec) - nd
        ep0, m0 = Episode.from_log(recs, env, upto=k0, resolve=False, branch=True, actor=recs[0].get("actor"), method="b1")
        if m0:
            continue
        n0, inc = len(ep0.nodes), ep0.incumbent()
        ep, m1 = Episode.from_log(recs, env, upto=len(dec), resolve=False, branch=True, actor=recs[0].get("actor"),
                                  method="b1")
        root = None
        o = recs[dec[k0]].get("outcome") or {}
        if o.get("kind") in ("solve", "divergence", "archive"):
            root = o.get("node")
        v = pkval.cbr1_t3_value(ep, n0, root, None if inc is None else inc.id, s.get("s_P"))
        # the early stop and the archive rule replayed decision by decision
        S = type("S", (), {})()
        S.ep, S.n_dec, S.lineage, S.cbr1_stop, S.t3_hist = None, 0, set(), False, []
        S.c0 = None if inc is None else __import__("dopt_rl.t3val", fromlist=["x"]).class_key(inc.design)
        S.raw0 = None if inc is None else float(inc.result.objective)
        L = None
        for j in range(nd):
            epj, _ = Episode.from_log(recs, env, upto=k0 + j + 1, resolve=False, branch=True,
                                      actor=recs[0].get("actor"), method="b1")
            oj = recs[dec[k0 + j]].get("outcome") or {}
            nid = oj.get("node") if oj.get("kind") in ("solve", "divergence", "archive") else None
            if nid is not None and (j == 0 or epj.nodes[nid].parent in S.lineage):
                S.lineage.add(nid)
            S.ep, S.n_dec = epj, j + 1
            hw._cbr1_step(S, nid)
            if S.cbr1_stop and L is None:
                L = j + 1
        arch = hw._cbr1_arch(S)
        rows.append({"fcr1_Gp": d["d0"]["Gp"], "fcr1_D": d["d0"]["D"], "cbr1": {k: v.get(k) for k in
                     ("Gp", "D", "gate", "B0", "m0", "raw0", "B_end", "classes_end", "fin_missing", "error")},
                     "L_stop": L, "n_dec": nd, "arch": [(a["key"].split("|", 1)[1], round(a["val"], 4)) for a in arch]})
        done += 1
        if done >= n:
            break
    for r in rows:
        print(json.dumps(r))
    g = [r["cbr1"]["Gp"] or 0.0 for r in rows]
    print(json.dumps({"windows": len(rows), "cbr1_Gp_pos": sum(x > 0 for x in g),
                      "fcr1_Gp_pos": sum((r["fcr1_Gp"] or 0) > 0 for r in rows),
                      "cbr1_D_neg": sum((r["cbr1"]["D"] or 0) < 0 for r in rows),
                      "fcr1_D_neg": sum((r["fcr1_D"] or 0) < 0 for r in rows),
                      "errors": sum(1 for r in rows if r["cbr1"].get("error")),
                      "L_stop": dict(Counter(str(r["L_stop"]) for r in rows))}))


def pool(impl, poolf, quotas, seed):
    import yaml
    from omegaconf import OmegaConf
    os.environ.update(DOPT_B1_POOL=os.path.dirname(poolf), DOPT_PKB1_QUOTAS=quotas, DOPT_CBR1_ARCH_SEED=seed)
    y = yaml.safe_load(open(os.path.join(impl, "configs", "b1_9b_cbr1.yaml")))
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
        src = "replay" if it.get("replay") else ("arch" if it.get("arch") else it.get("source"))
        c[(cell, src, it.get("cls"), it.get("value_fn"), it.get("window"))] += 1
    for k, v in sorted(c.items(), key=str):
        print(v, k)
    print("stats:", {k: v for k, v in ds.stats().items() if "draws" in k or "archive" in k})


if __name__ == "__main__":
    if sys.argv[1] == "value":
        value(sys.argv[2], int(sys.argv[3]))
    else:
        pool(*sys.argv[2:6])
