"""kshot3: one policy update (GPU) on one update's scored samples (kshot3_score.py), continuing the adapter and the
optimiser state of the previous update; saves both, so the run resumes after any update.

    python kshot3_update.py --config configs/rl/kshot3_drc.yaml --samples samples.jsonl --adapter-in DIR \\
        [--opt-in optimizer.pt] --out UPDATE_DIR

turn_grpo.train_masked with per-token advantages (adv_tok) and the truncated importance weight min(exp(lp_train -
lp_vllm), grpo.is_cap) (detached), rollout.temperature 1.0 (the sampler's), AdamW at a constant lr, clip
grpo.max_grad_norm, KL 0, one iteration. Writes UPDATE_DIR/adapter, UPDATE_DIR/optimizer.pt, UPDATE_DIR/train.json.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    ap = argparse.ArgumentParser()
    for x in ("config", "samples", "adapter_in", "out"):
        ap.add_argument("--" + x.replace("_", "-"), required=True, dest=x)
    ap.add_argument("--opt-in", default=None)
    ap.add_argument("--model", default=None, help="this cluster's copy of the weights (the config holds drc's)")
    a = ap.parse_args()
    import torch
    from llm_finetune.rl_dataxp import trainer as TR
    from llm_finetune.rl_dataxp.turn_grpo import train_masked
    t0 = time.time()
    cfg = TR.load_config(a.config, [])
    cfg["run_dir"] = a.out
    if a.model:
        cfg["model"]["path"] = a.model
    cfg["policy"]["init_adapter"] = a.adapter_in
    cfg.setdefault("rollout", {})["temperature"] = 1.0
    g = cfg["grpo"]
    g.update(iterations=1, kl_coef=0.0, kl_reference="base")
    os.makedirs(a.out, exist_ok=True)
    samples = [json.loads(l) for l in open(a.samples, encoding="utf-8") if l.strip()]
    dist = TR.Dist(int(cfg["dist"]["timeout_min"]))
    policy = TR.Policy(cfg, dist.device)
    opt = torch.optim.AdamW(policy.params, lr=float(g["lr"]), betas=tuple(float(b) for b in g["betas"]),
                            eps=float(g["eps"]), weight_decay=float(g["weight_decay"]))
    if a.opt_in:
        opt.load_state_dict(torch.load(a.opt_in, map_location=policy.device, weights_only=False))
        for pg in opt.param_groups:                       # the constant lr of this config
            pg["lr"] = float(g["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: 1.0)
    c0 = policy.checksum()
    t1 = time.time()
    m = train_masked(policy, samples, dist, cfg, opt, sched)
    m.update(samples=len(samples), t_load=round(t1 - t0, 1), t_train=round(time.time() - t1, 1),
             checksum_before=c0, checksum_after=policy.checksum(), adapter_in=a.adapter_in, opt_in=a.opt_in)
    policy.save_adapter(os.path.join(a.out, "adapter.tmp"))
    torch.save(opt.state_dict(), os.path.join(a.out, "optimizer.pt.tmp"))
    os.replace(os.path.join(a.out, "optimizer.pt.tmp"), os.path.join(a.out, "optimizer.pt"))
    if os.path.exists(os.path.join(a.out, "adapter")):
        raise SystemExit("%s/adapter exists already" % a.out)
    os.rename(os.path.join(a.out, "adapter.tmp"), os.path.join(a.out, "adapter"))
    json.dump(m, open(os.path.join(a.out, "train.json"), "w"), indent=1, default=str)
    print("UPDATE tokens %d | pg %.5f | grad norm %.3f | IS weight mean %s capped %s |logdiff| %s | peak %s GiB | "
          "load %.0f s train %.0f s" % (m.get("tokens", 0), m.get("pg") or 0.0, m.get("grad_norm") or 0.0,
                                         m.get("is_weight_mean"), m.get("is_capped_frac"), m.get("is_abs_logdiff_mean"),
                                         m.get("peak_mem_gib"), m["t_load"], m["t_train"]))
    print("KSHOT3_UPDATE_DONE")
    dist.close()


if __name__ == "__main__":
    main()
