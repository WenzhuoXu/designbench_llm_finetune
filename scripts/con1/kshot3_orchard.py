"""kshot3 on an Orchard 4-GPU node (coordinator 12-01): the same recipe and stop rules as kshot3_drc.sh, with two
long-lived processes instead of one engine and one trainer per update:
  gen    GPUs 0-1: one vLLM engine (tensor parallel 2, LoRA, max_loras 1 = the one adapter served); per update U it waits
         for upd_{U-1}/DONE (U = the first update: the given --adapter-in), loads that adapter as a new LoRA request
         (hot reload, no engine restart), selects update U's prompts (kshot3_build.select), samples (kshot3_rollout.
         rollout), scores (kshot3_score.py) and applies the stop rules, then writes upd_U/samples.done (or STOP).
  train  GPUs 2-3: torchrun, 2 ranks; the policy and the AdamW state stay in memory; per update U it waits for
         upd_U/samples.done, runs turn_grpo.train_masked (per-token advantages, IS weight, the samples sharded over the
         ranks, gradients all-reduced), and rank 0 saves upd_U/adapter + optimizer.pt + train.json, then upd_U/DONE.
Time limit: HOURS since RUN/t_start (copied from drc, so drc's hours count); an update is not begun when the last one's
duration would end past it. Resume: the first update without DONE.

    python kshot3_orchard.py gen   --rundir RUN --model M --pool POOL --adapter-in A [--hours 24]
    torchrun --nproc_per_node 2 kshot3_orchard.py train --rundir RUN --model M --config CFG --adapter-in A [--opt-in O]
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))


def ud(run, u):
    return os.path.join(run, "upd_%04d" % u)


def first_open(run):
    u = 1
    while os.path.exists(os.path.join(ud(run, u), "DONE")):
        u += 1
    return u


def log(run, msg):
    line = "%s %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)
    with open(os.path.join(run, "LOG.txt"), "a") as f:
        f.write(line + "\n")


def stop(run, why):
    with open(os.path.join(run, "STOP"), "w") as f:
        f.write(why + "\n")
    log(run, "RL loop ended: %s" % why)


def gen(a):
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from kshot3_rollout import make_llm, render_prompts, rollout
    import kshot3_build
    tok = AutoTokenizer.from_pretrained(a.model)
    t0 = time.time()
    # coordinator 12-01 after job 178540: eager mode (no CUDA-graph capture) and memory utilisation 0.9 on the H100s
    llm = make_llm(a.model, 2, 128, gpu_memory_utilization=0.9, enforce_eager=True)
    log(a.run, "orchard gen: engine ready %.0f s (tensor parallel 2, eager)" % (time.time() - t0))
    t_start = float(open(os.path.join(a.run, "t_start")).read().strip())
    u0 = first_open(a.run)
    u, last_min = u0, 0.0
    while not os.path.exists(os.path.join(a.run, "STOP")):
        if u > u0 or os.path.exists(os.path.join(ud(a.run, u - 1), "adapter", "adapter_model.safetensors")):
            prev = os.path.join(ud(a.run, u - 1), "adapter")      # the previous update's (written by train)
        else:
            prev = a.adapter_in                                   # the run's first update here: the given adapter
        el = time.time() - t_start
        if el + last_min * 60 > a.hours * 3600:
            stop(a.run, "time: %.0f min elapsed, the last update took %.0f min" % (el / 60, last_min))
            return
        D = ud(a.run, u)
        os.makedirs(D, exist_ok=True)
        t1 = time.time()
        log(a.run, "update %d START (adapter in %s)" % (u, prev))
        sel = argparse.Namespace(select=a.pool, update=u, out=os.path.join(D, "prompts.jsonl"))
        kshot3_build.select(sel)
        P = [json.loads(l) for l in open(os.path.join(D, "prompts.jsonl"), encoding="utf-8") if l.strip()]
        lora = LoRARequest("kshot3_u%d" % u, u, prev)
        C, n_tok = rollout(llm, lora, tok, P, render_prompts(tok, P), u, 8, 8000, 1024,
                           os.path.join(D, "rollouts.jsonl"), t1)
        open(os.path.join(D, "rollouts.done"), "w").close()
        log(a.run, "update %d rollouts: %d samples | %s | completion tokens %d | %.0f s" % (
            u, 8 * len(P), dict(C), n_tok, time.time() - t1))
        env = dict(os.environ, CON1_LIB=HERE, CUDA_VISIBLE_DEVICES="")
        r = subprocess.run([sys.executable, os.path.join(HERE, "kshot3_score.py"), "--prompts",
                            os.path.join(D, "prompts.jsonl"), "--rollouts", os.path.join(D, "rollouts.jsonl"),
                            "--model", a.model, "--out", os.path.join(D, "samples.jsonl"), "--stats",
                            os.path.join(D, "stats.json")], env=env, capture_output=True, text=True)
        open(os.path.join(D, "score.log"), "w").write(r.stdout + r.stderr)
        if r.returncode != 0:
            stop(a.run, "score failed at update %d: %s" % (u, r.stderr[-300:]))
            return
        log(a.run, "update %d score: %s" % (u, [l for l in r.stdout.splitlines() if l.startswith("SCORE")][0]))
        s = json.load(open(os.path.join(D, "stats.json")))
        if u == 1 and s["mixed_group_share"] < 0.25:
            stop(a.run, "stop rule at update 1: no signal: mixed group share %.3f < .25" % s["mixed_group_share"])
            return
        if s["unparseable_share"] > 0.10:
            stop(a.run, "stop rule at update %d: unparseable share %.3f > .10" % (u, s["unparseable_share"]))
            return
        open(os.path.join(D, "samples.done"), "w").close()
        while not os.path.exists(os.path.join(D, "DONE")):           # the trainer's update (on-policy: wait for it)
            if os.path.exists(os.path.join(a.run, "STOP")):
                return
            time.sleep(20)
        last_min = (time.time() - t1) / 60
        tr = json.load(open(os.path.join(D, "train.json")))
        log(a.run, "update %d END (%.0f min): train %.0f s, grad norm %.3f, IS weight %.3f | mean R %.3f | mixed %.3f | "
                   "unparseable %.3f | think closed %.3f | tokens %d" % (
                       u, last_min, tr["t_train"], tr.get("grad_norm") or 0, tr.get("is_weight_mean") or 0,
                       s["mean_R_by_sample"], s["mixed_group_share"], s["unparseable_share"], s["think_closed_share"],
                       s["completion_tokens"]))
        u += 1


def train(a):
    import torch
    from llm_finetune.rl_dataxp import trainer as TR
    from llm_finetune.rl_dataxp.turn_grpo import train_masked
    cfg = TR.load_config(a.config, [])
    cfg["run_dir"] = a.run
    if a.model:                                            # this cluster's copy of the weights (the config holds drc's)
        cfg["model"]["path"] = a.model
    u = first_open(a.run)
    prev_dir = ud(a.run, u - 1)
    cfg["policy"]["init_adapter"] = os.path.join(prev_dir, "adapter") if u > 1 and os.path.exists(
        os.path.join(prev_dir, "adapter")) else a.adapter_in
    cfg.setdefault("rollout", {})["temperature"] = 1.0
    g = cfg["grpo"]
    g.update(iterations=1, kl_coef=0.0, kl_reference="base")
    dist = TR.Dist(int(cfg["dist"]["timeout_min"]))
    policy = TR.Policy(cfg, dist.device)
    dist.broadcast_params(policy.params)
    opt = torch.optim.AdamW(policy.params, lr=float(g["lr"]), betas=tuple(float(b) for b in g["betas"]),
                            eps=float(g["eps"]), weight_decay=float(g["weight_decay"]))
    opt_in = os.path.join(prev_dir, "optimizer.pt") if u > 1 and os.path.exists(os.path.join(prev_dir, "optimizer.pt")) \
        else a.opt_in
    if opt_in:
        opt.load_state_dict(torch.load(opt_in, map_location=policy.device, weights_only=False))
        for pg in opt.param_groups:
            pg["lr"] = float(g["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: 1.0)
    if dist.rank == 0:
        log(a.run, "orchard train: %d ranks, adapter %s, optimizer %s, from update %d" % (
            dist.world, cfg["policy"]["init_adapter"], opt_in, u))
    # start gate (12-01): no training here until RUN/GO exists, i.e. until drc has been stopped after this job came up
    # healthy (the watcher writes GO), so the two never train at once
    while not os.path.exists(os.path.join(a.run, "GO")):
        if os.path.exists(os.path.join(a.run, "STOP")):
            dist.barrier()
            dist.close()
            return
        time.sleep(20)
    if dist.rank == 0:
        log(a.run, "orchard train: GO present, training enabled")
    while True:
        D = ud(a.run, u)
        while not os.path.exists(os.path.join(D, "samples.done")):
            if os.path.exists(os.path.join(a.run, "STOP")):
                dist.barrier()
                dist.close()
                return
            time.sleep(20)
        t1 = time.time()
        samples = [json.loads(l) for l in open(os.path.join(D, "samples.jsonl"), encoding="utf-8") if l.strip()]
        c0 = policy.checksum()
        m = train_masked(policy, samples, dist, cfg, opt, sched)
        m.update(samples=len(samples), t_train=round(time.time() - t1, 1), checksum_before=c0,
                 checksum_after=policy.checksum(), ranks=dist.world)
        if dist.rank == 0:
            policy.save_adapter(os.path.join(D, "adapter.tmp"))
            torch.save(opt.state_dict(), os.path.join(D, "optimizer.pt.tmp"))
            os.replace(os.path.join(D, "optimizer.pt.tmp"), os.path.join(D, "optimizer.pt"))
            os.rename(os.path.join(D, "adapter.tmp"), os.path.join(D, "adapter"))
            json.dump(m, open(os.path.join(D, "train.json"), "w"), indent=1, default=str)
            if os.path.exists(os.path.join(ud(a.run, u - 1), "optimizer.pt")):
                os.remove(os.path.join(ud(a.run, u - 1), "optimizer.pt"))
            open(os.path.join(D, "DONE"), "w").close()
        dist.barrier()
        u += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen", "train"])
    ap.add_argument("--rundir", dest="run", required=True)   # not --run: torchrun reads it as its --run-path
    ap.add_argument("--model")
    ap.add_argument("--pool")
    ap.add_argument("--config")
    ap.add_argument("--adapter-in", required=True)
    ap.add_argument("--opt-in", default=None)
    ap.add_argument("--hours", type=float, default=24.0)
    a = ap.parse_args()
    (gen if a.mode == "gen" else train)(a)


if __name__ == "__main__":
    main()
