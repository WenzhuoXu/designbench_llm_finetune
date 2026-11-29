"""api1 turn GRPO (spec analysis/plan_20261128/api1_method.md): on-policy RL of single turns -- up to 4 simulator calls,
then a commit -- from states of the model's own episodes (harness v3ra one-turn mode), from the untrained base.

    torchrun --nproc_per_node 2 -m llm_finetune.rl_dataxp.turn_grpo --config configs/rl/api1_turn_grpo.yaml \\
        run_dir=/path/run rollout.servers='["http://127.0.0.1:8001/v1", ...]'

Step k (every step ends with an atomic checkpoint, so a preempted or requeued job resumes at the step it lost):
  1. rank 0 publishes ckpt/step_k/adapter to the servers as policy_sk; draws states.per_step states of the current pool
     segment (states.batch: 'balanced' = per_step / families from each family, 'family' = all from one family,
     rotating with the step), group_size turn samples each (seeds stable in (seed, step, j, m)); with states.nudge_frac
     > 0 that share of the samples (stable) carries the nudge line;
  2. rollout.py run (one child process per sample, resumable by key) in the simulator env;
  3. r = V - reward.k_cost * k (V: the harness's commit outcome; k: the turn's simulator charges); advantage
     A = r - mean r of the state's samples, no std division; every reply of a sample is one training sample (prompt
     ids, completion ids; the forced-close tokens masked) with that A;
  4. one update (grpo.iterations 1: the PPO ratio is 1, clip .2 kept for iterations > 1): token sum of
     -A ratio + kl_coef k3(base), divided by the step's loss tokens; AdamW; grad clip;
  5. checkpoint step k+1; metrics.jsonl gets the step's reward, V, calls, KL, grad norm, ...
Refresh (states.refresh_steps): before such a step the current policy plays fresh pool problems (states.refresh_*),
its turn starts become the next segment's pool (api1_states states + sigma in the simulator env).
Dev (dev.every): the dev problems at B dev.budget with evaluation sampling and the current adapter (dev/step_k.jsonl);
Y = mean over problems of the mean over N in dev.ns of [feasible within N calls]; dev.step0_file is step 0's read.
At dev.stop_step the run stops itself (STOPPED.json, exit 4) when Y has not risen by dev.stop_se se over step 0
(paired bootstrap over problems).
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import zlib
from typing import Optional

from . import trainer as TR
from .diskio import retry_when_full, write_text

REPO_ROOT = TR.REPO_ROOT

API1 = {
    "rollout": {"python": None, "servers": [], "temperature": 1.0, "top_p": 1.0, "top_k": 0, "workers": 64,
                "server_wait_s": 3600, "max_crash_frac": 0.1, "think_cap": 3000, "keep_full_every": 10},
    "states": {"files": [], "sigma_files": [], "per_step": 16, "group_size": 8,
               "families": ["circuit2", "engibench", "frame3d2", "grid2", "grid2op", "photonics", "seir2", "traffic2"],
               "batch": "balanced", "skip_long": True, "nudge_frac": 0.0, "refresh_steps": [20, 40],
               "refresh_problems": None, "refresh_skip_per_family": 60, "refresh_per_family": 40,
               "refresh_budgets": [8, 16, 24], "refresh_workers": 48, "problems": []},
    "reward": {"k_cost": 0.1},
    "dev": {"problems": None, "every": 10, "budget": 20, "temperature": 0.8, "top_p": 0.95, "top_k": 20,
            "step0_file": None, "stop_step": 20, "stop_se": 2.0, "ns": [5, 10, 20]},
    "grpo": {"steps": 60, "lr": 1.0e-5, "warmup_steps": 0, "kl_coef": 0.001, "kl_reference": "base",
             "clip_eps_low": 0.2, "clip_eps_high": 0.2, "iterations": 1, "max_grad_norm": 1.0},
    "checkpoint": {"keep_last": 2, "keep_adapter_every": 5, "keep_adapter_steps": [20, 40, 60]},
}
FP_KEYS = [("seed",), ("model", "path"), ("policy",), ("harness",), ("reward",), ("states", "per_step"),
           ("states", "group_size"), ("states", "batch"), ("states", "nudge_frac"), ("rollout", "temperature"),
           ("rollout", "top_p"), ("rollout", "top_k"), ("rollout", "think_cap"), ("grpo", "lr"), ("grpo", "kl_coef"),
           ("grpo", "clip_eps_low"), ("grpo", "clip_eps_high"), ("grpo", "iterations"), ("grpo", "max_grad_norm")]


def load_config(path: Optional[str], overrides) -> dict:
    cfg = copy.deepcopy(TR.DEFAULTS)
    TR.deep_update(cfg, copy.deepcopy(API1))
    if path:
        import yaml
        TR.deep_update(cfg, yaml.safe_load(open(path)) or {})
    return TR.apply_overrides(cfg, list(overrides))


def fingerprint(cfg: dict) -> str:
    sub = {}
    for path in FP_KEYS:
        node = cfg
        for p in path:
            node = node.get(p) if isinstance(node, dict) else None
        sub[".".join(path)] = node
    return hashlib.sha1(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()[:16]


def stable(*parts) -> int:
    return zlib.crc32(json.dumps(parts, default=str).encode()) & 0x7FFFFFFF


def log_to(run_dir):
    def log(s):
        line = "[%s] %s" % (time.strftime("%F %T"), s)
        print(line, flush=True)
        try:
            with open(os.path.join(run_dir, "logs", "turn_grpo.log"), "a") as f:
                f.write(line + "\n")
        except OSError:
            pass
    return log


# ------------------------------------------------------------------ states

def read_jsonl(paths):
    for p in paths:
        for line in open(p):
            if line.strip():
                yield json.loads(line)


def load_pool(state_files, sigma_files, families, skip_long) -> dict:
    """family -> states (with sigma) in a stable order; states without sigma, long grid2op ones (training only) and
    states whose rebuild did not match are left out."""
    sig = {r["sid"]: r for r in read_jsonl(sigma_files)}      # a later file's row for a sid wins
    by = collections.defaultdict(list)
    for s in read_jsonl(state_files):
        g = sig.get(s["sid"])
        if s["variant"] not in families or g is None or not g.get("replay_ok") or (skip_long and s.get("long")):
            continue
        s = dict(s, sigma=g.get("sigma"), bad0=g.get("bad0"), sigma_src="state")
        by[s["variant"]].append(s)
    # a state whose applicable legal set has fewer than 2 moves has no spread of its own: its family's median sigma
    for v, ss in by.items():
        have = sorted(x["sigma"] for x in ss if x.get("sigma"))
        med = have[len(have) // 2] if have else None
        for x in ss:
            if not x.get("sigma"):
                x["sigma"], x["sigma_src"] = med, "family_median"
    for v in by:
        by[v].sort(key=lambda s: (stable("api1-pool", s["sid"]), s["sid"]))
    return dict(by)


def draw_states(pool: dict, cfg: dict, step: int, seg_start: int) -> list:
    st = cfg["states"]
    fams = [f for f in st["families"] if pool.get(f)]
    n, i = int(st["per_step"]), step - seg_start
    out = []
    if st["batch"] == "family":
        f = fams[step % len(fams)]
        P = pool[f]
        rounds = (step - seg_start) // len(fams)
        out = [P[(rounds * n + j) % len(P)] for j in range(n)]
    else:
        per = n // len(fams)
        extra = n - per * len(fams)
        for fi, f in enumerate(fams):
            P = pool[f]
            k = per + (1 if (fi - step) % len(fams) < extra else 0)
            out += [P[(i * per + j) % len(P)] for j in range(k)]
    return out


def turn_episodes(states: list, cfg: dict, step: int, n_servers: int, tag: str = "s") -> list:
    st = cfg["states"]
    eps = []
    for j, s in enumerate(states):
        g = "%s%05d/%02d" % (tag, step, j)
        for m in range(int(st["group_size"])):
            nudge = bool(st["nudge_frac"]) and (stable(cfg["seed"], "nudge", step, j, m) % 1000) < 1000 * float(st["nudge_frac"])
            s0 = dict(s["state0"], sigma=s.get("sigma"), bad0=s.get("bad0", s["state0"].get("bad0")), nudge=nudge,
                      seed=stable(cfg["seed"], step, j, m), sid=s["sid"])
            eps.append({"key": "%s/m%d" % (g, m), "group": g, "member": m, "variant": s["variant"],
                        "spec": dict(s["spec"], api1_state=s0), "seed": None, "server": j % max(1, n_servers)})
    return eps


# ------------------------------------------------------------------ rollouts (simulator env)

def harness_argv(cfg: dict, budget: int, top_p, top_k, keep_ids: bool) -> list:
    argv = list(cfg["harness"]["argv"]) + ["--budget", str(budget), "--think-cap", str(cfg["rollout"]["think_cap"]),
                                           "--top-p", str(top_p), "--top-k", str(top_k)]
    return argv + (["--keep-token-ids"] if keep_ids else [])


def run_rollout(cfg: dict, req: dict, req_path: str, out_path: str) -> None:
    r = cfg["rollout"]
    retry_when_full(lambda: write_text(req_path, json.dumps(req)), req_path, float(cfg.get("disk_full_wait_min") or 0))
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update({k: str(v) for k, v in (cfg["harness"].get("env") or {}).items()})
    rc = subprocess.run([r["python"], "-m", "llm_finetune.rl_dataxp.rollout", "run", "--request", req_path,
                         "--out", out_path], env=env, cwd=REPO_ROOT).returncode
    if rc != 0:
        raise RuntimeError("rollout %s exited %d" % (out_path, rc))


def sim_call(cfg: dict, args: list) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update({k: str(v) for k, v in (cfg["harness"].get("env") or {}).items()})
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rc = subprocess.run([cfg["rollout"]["python"]] + args, env=env, cwd=REPO_ROOT).returncode
    if rc != 0:
        raise RuntimeError("%s exited %d" % (" ".join(args[:3]), rc))


def load_records(path: str, keys: list) -> list:
    got = {}
    for line in open(path):
        if line.strip():
            rec = json.loads(line)
            got[rec["key"]] = rec
    missing = [k for k in keys if k not in got]
    if missing:
        raise RuntimeError("%d records missing from %s, e.g. %s" % (len(missing), path, missing[:3]))
    return [got[k] for k in keys]


# ------------------------------------------------------------------ samples

def build_samples(records: list, k_cost: float) -> tuple:
    """(training samples, stats). One sample per reply; the advantage is the sample's r minus its group's mean."""
    groups = collections.defaultdict(list)
    st = collections.Counter()
    for rec in records:
        ep = rec["episode"]
        turns = ep.get("turns") or []
        if ep.get("crashed") or not turns or turns[0].get("V") is None:
            st["dropped"] += 1
            continue
        t = turns[0]
        r = float(t["V"]) - k_cost * float(t.get("charged") or 0)
        groups[rec["group"]].append((rec, t, r))
        st["n"] += 1
        st["V_sum"] += float(t["V"])
        st["r_sum"] += r
        st["k_sum"] += float(t.get("charged") or 0)
        st["feasible"] += int(bool(t.get("feasible_after")))
        st["refused"] += int(str(t.get("fail") or "").startswith("illegal"))
        st["no_commit"] += int(t.get("fail") in ("no_action", "unparsed", "think_unclosed", "reply_cap", "over_budget"))
        nc = sum(1 for c in t.get("calls") or [] if not c.get("parse"))
        st["called"] += int(nc > 0)
        st["calls"] += nc
        st["cached"] += int(bool((t.get("commit") or {}).get("cached")))
        st["nudged"] += int(bool(t.get("nudge")))
        st["replies"] += len(t.get("replies") or [])
        st["forced"] += sum(1 for x in t.get("replies") or [] if x.get("think_forced"))
        st["replay_mismatch"] += int("replay_mismatch" in ep)
        st["fam_" + rec["variant"]] += 1
    samples = []
    zero = 0
    for g, items in sorted(groups.items()):
        rs = [x[2] for x in items]
        mean = sum(rs) / len(rs)
        if max(rs) - min(rs) <= 1e-12:
            zero += 1
            continue
        for rec, t, r in items:
            A = r - mean
            for rep in t.get("replies") or []:
                p, c = rep.get("prompt_token_ids"), rep.get("token_ids")
                if not p or not c:
                    st["reply_no_ids"] += 1
                    continue
                mask = [1.0] * len(c)
                f = rep.get("forced")
                if f:
                    for i in range(int(f[0]), min(int(f[1]), len(c))):
                        mask[i] = 0.0
                samples.append({"prompt_ids": p, "completion_ids": c, "mask": mask, "advantage": A, "weight": 1.0,
                                "key": rec["key"], "variant": rec["variant"]})
    n = max(1, st["n"])
    stats = {"samples_turns": st["n"], "dropped": st["dropped"], "groups": len(groups), "groups_zero_var": zero,
             "reward_mean": st["r_sum"] / n, "V_mean": st["V_sum"] / n, "charged_mean": st["k_sum"] / n,
             "feasible_rate": st["feasible"] / n, "refused_rate": st["refused"] / n, "no_commit_rate": st["no_commit"] / n,
             "call_rate": st["called"] / n, "calls_per_turn": st["calls"] / n, "cached_rate": st["cached"] / n,
             "nudged": st["nudged"], "replies": st["replies"], "forced_rate": st["forced"] / max(1, st["replies"]),
             "replay_mismatch": st["replay_mismatch"], "reply_no_ids": st["reply_no_ids"], "train_samples": len(samples),
             "families": {k[4:]: v for k, v in st.items() if k.startswith("fam_")}}
    return samples, stats


def train_masked(policy, samples: list, dist, cfg: dict, opt, sched) -> dict:
    """trainer.train_on_samples with a per-token mask (the forced-close tokens carry no loss)."""
    import torch
    g = cfg["grpo"]
    T = float(cfg["rollout"]["temperature"])
    mine = TR.shard_samples(samples, dist.world, dist.rank)
    n_tok = sum(sum(s["mask"]) for s in samples)
    stats = torch.zeros(7, dtype=torch.float64, device=policy.device)   # tokens pg kl logp clipped adv*tok samples
    if n_tok == 0:
        return {"skipped_update": True}
    cuda = policy.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(policy.device)
    old, ref = {}, {}
    gn = 0.0
    for it in range(int(g["iterations"])):
        for i, s in enumerate(mine):
            m = torch.tensor(s["mask"], device=policy.device, dtype=torch.float32)
            if it == 0 and g["kl_coef"]:
                ref[i] = policy.ref_logprobs(s["prompt_ids"], s["completion_ids"], T)
            lp, _ = policy.logprobs(s["prompt_ids"], s["completion_ids"], T)
            if it == 0:
                old[i] = lp.detach()
            ratio = torch.exp(lp - old[i])
            A = float(s["advantage"])
            pg = torch.maximum(-A * ratio, -A * torch.clamp(ratio, 1 - g["clip_eps_low"], 1 + g["clip_eps_high"]))
            loss_tok = pg
            if g["kl_coef"]:
                d = ref[i] - lp
                kl = torch.exp(d) - d - 1
                loss_tok = loss_tok + g["kl_coef"] * kl
            ((loss_tok * m).sum() / n_tok).backward()
            if it == 0:
                with torch.no_grad():
                    stats[0] += m.sum().double()
                    stats[1] += (pg * m).sum().double()
                    if g["kl_coef"]:
                        stats[2] += (kl * m).sum().double()
                    stats[3] += (lp * m).sum().double()
                    stats[4] += (((ratio < 1 - g["clip_eps_low"]) | (ratio > 1 + g["clip_eps_high"])).float() * m).sum().double()
                    stats[5] += A * m.sum().double()
                    stats[6] += 1
        dist.all_reduce_grads(policy.params)
        gn = float(torch.nn.utils.clip_grad_norm_(policy.params, float(g["max_grad_norm"])))
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
    dist.all_reduce_(stats)
    peak = torch.tensor([torch.cuda.max_memory_allocated(policy.device) / 2 ** 30 if cuda else 0.0],
                        dtype=torch.float64, device=policy.device)
    dist.all_reduce_(peak, op="max")
    t = max(1.0, float(stats[0]))
    return {"tokens": int(stats[0]), "pg": float(stats[1]) / t, "kl": float(stats[2]) / t if g["kl_coef"] else None,
            "logp_mean": float(stats[3]) / t, "clip_frac": float(stats[4]) / t, "adv_token_mean": float(stats[5]) / t,
            "trained_samples": int(stats[6]), "grad_norm": gn, "lr": sched.get_last_lr()[0], "skipped_update": False,
            "peak_mem_gib": round(float(peak[0]), 2) if cuda else None,
            "max_sample_tokens": max(len(s["prompt_ids"]) + len(s["completion_ids"]) for s in samples)}


# ------------------------------------------------------------------ dev curve

def dev_read(path: str, ns) -> dict:
    """problem -> [feasible within N calls for N in ns] (feasible-start problems left out)."""
    out = {}
    for line in open(path):
        if not line.strip():
            continue
        rec = json.loads(line)
        ep = rec["episode"]
        if ep.get("feasible_start") or ep.get("crashed"):
            continue
        hit = ep.get("calls_to_feasible")
        out[rec["problem_id"]] = [float(hit is not None and hit <= n) for n in ns]
    return out


def dev_compare(cur: dict, base: dict, reps: int = 10000, seed: int = 0) -> dict:
    keys = sorted(set(cur) & set(base))
    if not keys:
        return {"n": 0}
    d = [sum(cur[k]) / len(cur[k]) - sum(base[k]) / len(base[k]) for k in keys]
    y = sum(sum(cur[k]) / len(cur[k]) for k in keys) / len(keys)
    y0 = sum(sum(base[k]) / len(base[k]) for k in keys) / len(keys)
    rng = random.Random(seed)
    boots = []
    for _ in range(reps):
        boots.append(sum(d[rng.randrange(len(d))] for _ in d) / len(d))
    m = sum(boots) / reps
    se = (sum((b - m) ** 2 for b in boots) / (reps - 1)) ** 0.5
    per_n = [sum(cur[k][i] for k in keys) / len(keys) for i in range(len(next(iter(cur.values()))))]
    return {"n": len(keys), "Y": y, "Y0": y0, "diff": y - y0, "se": se, "per_N": per_n}


# ------------------------------------------------------------------ main loop

def train(cfg: dict) -> int:
    import torch
    from . import vllm_admin
    run_dir = cfg["run_dir"]
    if not run_dir or not cfg["model"]["path"]:
        raise SystemExit("run_dir and model.path must be set")
    dist = TR.Dist(int(cfg["dist"]["timeout_min"]))
    wait_min = float(cfg.get("disk_full_wait_min") or 0)
    log = log_to(run_dir) if dist.rank == 0 else (lambda s: None)
    if dist.rank == 0:
        os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "rollouts"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "dev"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "pool"), exist_ok=True)
    dist.barrier()
    sp = os.path.join(run_dir, "STOPPED.json")
    if os.path.exists(sp) and not cfg["guards"].get("ignore_stopped"):
        raise SystemExit("run stopped earlier: %s" % open(sp).read())
    fp = fingerprint(cfg)
    random.seed(int(cfg["seed"]) + dist.rank)
    torch.manual_seed(int(cfg["seed"]))
    policy = TR.Policy(cfg, dist.device)
    dist.broadcast_params(policy.params)
    g = cfg["grpo"]
    opt = torch.optim.AdamW(policy.params, lr=float(g["lr"]), betas=tuple(g["betas"]), eps=float(g["eps"]),
                            weight_decay=float(g["weight_decay"]))
    warm = max(0, int(g["warmup_steps"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: min(1.0, (n + 1) / (warm + 1)) if warm else 1.0)
    start = TR.latest_ckpt(run_dir)
    if start is None:
        start = 0
        TR.save_ckpt(run_dir, 0, policy, opt, sched, dist, {"fingerprint": fp}, wait_min, log)
        log("initial checkpoint written (fresh LoRA, checksum %.6g)" % policy.checksum())
    else:
        stt = TR.load_ckpt(run_dir, start, policy, opt, sched, dist)
        if stt.get("fingerprint") != fp and not cfg["allow_config_change"]:
            raise SystemExit("config fingerprint %s differs from the checkpoint's %s" % (fp, stt.get("fingerprint")))
        log("resumed from step %d" % start)
    if dist.rank == 0:
        write_text(os.path.join(run_dir, "config.resolved.json"), json.dumps(dict(cfg, fingerprint=fp, started_at_step=start), indent=1))
    r, S, dv = cfg["rollout"], cfg["states"], cfg["dev"]
    n_servers = len(r["servers"]) or 1
    refresh = sorted(int(x) for x in S["refresh_steps"] or [])
    history = {s: m for s, m in TR.read_metrics(run_dir).items() if s < start}
    base_dev = dev_read(dv["step0_file"], dv["ns"]) if dv.get("step0_file") else None

    def segment(step):
        """(segment index, its first step, its state files, its sigma files)."""
        k = sum(1 for x in refresh if x <= step)
        if k == 0:
            return 0, 0, list(S["files"]), list(S["sigma_files"])
        d = os.path.join(run_dir, "pool", "seg%d" % k)
        return k, refresh[k - 1], [os.path.join(d, "states.jsonl")], [os.path.join(d, "sigma.jsonl")]

    def publish(step):
        name = "policy_s%05d" % step
        vllm_admin.wait_ready(r["servers"], r["server_wait_s"])
        vllm_admin.publish(r["servers"], name, os.path.abspath(os.path.join(TR.ckpt_dir(run_dir, step), "adapter")))
        return name

    def do_refresh(step, k):
        """rank 0: the policy's own episodes on fresh pool problems -> segment k's states and sigma."""
        d = os.path.join(run_dir, "pool", "seg%d" % k)
        os.makedirs(d, exist_ok=True)
        if os.path.exists(os.path.join(d, "DONE")):
            return
        name = publish(step)
        prob = S["refresh_problems"]
        by = collections.defaultdict(list)
        for rr in read_jsonl([prob]):
            by[rr["variant"]].append(rr)
        skip = int(S["refresh_skip_per_family"]) + (k - 1) * int(S["refresh_per_family"])
        eps, j = [], 0
        for v in sorted(by):
            if v not in S["families"]:
                continue
            for rr in by[v][skip: skip + int(S["refresh_per_family"])]:
                spec = dict(rr["spec"])
                spec["api1_budget"] = S["refresh_budgets"][stable("api1-budget", spec["problem_id"]) % len(S["refresh_budgets"])]
                eps.append({"key": "refresh%d/r1/%s" % (k, spec["problem_id"]), "group": "refresh%d/r1" % k, "member": 1,
                            "variant": v, "spec": spec, "seed": None, "server": j % n_servers})
                j += 1
        req = {"script": cfg["harness"]["script"], "harness_argv": harness_argv(cfg, 20, r["top_p"], r["top_k"], False),
               "servers": r["servers"], "model": name, "policy_label": "refresh%d" % k, "temperature": r["temperature"],
               "turns": 20, "inject": {}, "require_token_ids": False, "workers": r["workers"], "env": {},
               "episodes": eps, "disk_full_wait_min": wait_min}
        log("refresh %d at step %d: %d episodes of the policy on pool problems [%d, %d) per family"
            % (k, step, len(eps), skip, skip + int(S["refresh_per_family"])))
        run_rollout(cfg, req, os.path.join(d, "episodes.request.json"), os.path.join(d, "episodes.jsonl"))
        sim_call(cfg, ["-m", "llm_finetune.rl_dataxp.api1_states", "states", "--episodes", os.path.join(d, "episodes.jsonl"),
                       "--problems", prob, "--out", os.path.join(d, "states.jsonl")])
        sim_call(cfg, ["-m", "llm_finetune.rl_dataxp.api1_states", "sigma", "--script", cfg["harness"]["script"],
                       "--code", cfg["harness"]["argv"][cfg["harness"]["argv"].index("--code") + 1],
                       "--states", os.path.join(d, "states.jsonl"), "--workers", str(S["refresh_workers"]),
                       "--out", os.path.join(d, "sigma.jsonl")] + (["--open-rules"] if "--open-rules" in cfg["harness"]["argv"] else []))
        write_text(os.path.join(d, "DONE"), time.strftime("%F %T"))

    def do_dev(step):
        """rank 0: the dev problems with the adapter of step `step`; returns the comparison with step 0."""
        out = os.path.join(run_dir, "dev", "step_%05d.jsonl" % step)
        name = publish(step)
        eps = []
        for j, rr in enumerate(read_jsonl([dv["problems"]])):
            eps.append({"key": "dev%05d/r1/%s" % (step, rr["spec"]["problem_id"]), "group": "dev%05d/r1" % step,
                        "member": 1, "variant": rr["variant"], "spec": rr["spec"], "seed": None, "server": j % n_servers})
        req = {"script": cfg["harness"]["script"], "harness_argv": harness_argv(cfg, int(dv["budget"]), dv["top_p"], dv["top_k"], False),
               "servers": r["servers"], "model": name, "policy_label": "dev%05d" % step, "temperature": dv["temperature"],
               "turns": 20, "inject": {}, "require_token_ids": False, "workers": r["workers"], "env": {},
               "episodes": eps, "disk_full_wait_min": wait_min}
        run_rollout(cfg, req, out.replace(".jsonl", ".request.json"), out)
        if base_dev is None:
            return {"n": 0}
        return dev_compare(dev_read(out, dv["ns"]), base_dev)

    pool_cache = {}
    try:
        for step in range(start, int(g["steps"])):
            t0 = time.time()
            k, seg0, sfiles, gfiles = segment(step)
            err, stop = None, None
            dpath = os.path.join(run_dir, "dev", "step_%05d.done" % step)
            if dist.rank == 0:
                try:
                    if dv.get("every") and step > 0 and step % int(dv["every"]) == 0 and not os.path.exists(dpath):
                        dev_res = do_dev(step)
                        write_text(dpath, json.dumps(dev_res))
                        log("dev step %d: %s" % (step, json.dumps(dev_res)))
                    if os.path.exists(dpath) and step == int(dv["stop_step"]):
                        dres = json.load(open(dpath))
                        if dres.get("n") and dres["diff"] < float(dv["stop_se"]) * dres["se"]:
                            stop = ("dev Y %.3f vs step 0 %.3f: diff %+.3f < %.1f se (%.3f) after %d steps" % (
                                dres["Y"], dres["Y0"], dres["diff"], float(dv["stop_se"]), dres["se"], step))
                except Exception as e:                       # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    err = "%s: %s" % (type(e).__name__, e)
            err, stop = dist.broadcast_object((err, stop))
            if err:
                raise RuntimeError("step %d failed on rank 0: %s" % (step, err))
            if stop:
                if dist.rank == 0:
                    write_text(sp, json.dumps({"step": step, "reason": stop}))
                    log("STOPPED before step %d: %s" % (step, stop))
                dist.barrier()
                return 4
            if dist.rank == 0:
                try:
                    if step in refresh:
                        do_refresh(step, k)
                    if k not in pool_cache:
                        pool_cache[k] = load_pool(sfiles, gfiles, S["families"], S["skip_long"])
                        log("pool segment %d: %s states" % (k, {f: len(v) for f, v in sorted(pool_cache[k].items())}))
                    states = draw_states(pool_cache[k], cfg, step, seg0)
                    eps = turn_episodes(states, cfg, step, n_servers)
                    name = publish(step)
                    req = {"script": cfg["harness"]["script"],
                           "harness_argv": harness_argv(cfg, 20, r["top_p"], r["top_k"], True), "servers": r["servers"],
                           "model": name, "policy_label": name, "temperature": r["temperature"], "turns": 20,
                           "inject": {}, "require_token_ids": False, "workers": r["workers"], "env": {}, "episodes": eps,
                           "disk_full_wait_min": wait_min}
                    path = os.path.join(run_dir, "rollouts", "step_%05d.jsonl" % step)
                    run_rollout(cfg, req, path.replace(".jsonl", ".request.json"), path)
                    recs = load_records(path, [e["key"] for e in eps])
                    crashed = sum(1 for x in recs if x["episode"].get("crashed"))
                    if crashed > float(r["max_crash_frac"]) * len(recs):
                        raise RuntimeError("step %d: %d of %d samples crashed" % (step, crashed, len(recs)))
                except Exception as e:                       # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    err = "%s: %s" % (type(e).__name__, e)
            err = dist.broadcast_object(err)
            if err:
                raise RuntimeError("step %d failed on rank 0: %s" % (step, err))
            keys = dist.broadcast_object([e["key"] for e in eps] if dist.rank == 0 else None)
            path = os.path.join(run_dir, "rollouts", "step_%05d.jsonl" % step)
            recs = load_records(path, keys)
            t_roll = time.time() - t0
            samples, sstats = build_samples(recs, float(cfg["reward"]["k_cost"]))
            t1 = time.time()
            tstats = train_masked(policy, samples, dist, cfg, opt, sched)
            t_train = time.time() - t1
            m = {"step": step, "segment": k, **sstats, **tstats, "t_rollout": round(t_roll, 1),
                 "t_train": round(t_train, 1), "time": time.strftime("%F %T")}
            if os.path.exists(dpath):
                m["dev"] = json.load(open(dpath))
            t2 = time.time()
            TR.save_ckpt(run_dir, step + 1, policy, opt, sched, dist, {"fingerprint": fp}, wait_min, log)
            m["t_ckpt"] = round(time.time() - t2, 1)
            if dist.rank == 0:
                retry_when_full(lambda: TR.append_metrics(run_dir, m), "metrics.jsonl", wait_min, log)
                retry_when_full(lambda: TR.prune_ckpts(run_dir, cfg, step + 1), "ckpt prune", wait_min, log)
                if r.get("keep_full_every") and step % int(r["keep_full_every"]):
                    compact(path)
                log("step %d | r %.3f V %.3f k %.2f | feas %.3f refused %.3f nocommit %.3f | call %.3f cached %.3f | "
                    "groups %d (%d zero-var) samples %d tok %s | pg %.4f kl %s gn %.3f | roll %.0fs train %.0fs | peak %s GiB" % (
                        step, m["reward_mean"], m["V_mean"], m["charged_mean"], m["feasible_rate"], m["refused_rate"],
                        m["no_commit_rate"], m["call_rate"], m["cached_rate"], m["groups"], m["groups_zero_var"],
                        m["train_samples"], m.get("tokens"), m.get("pg") or 0.0, m.get("kl"), m.get("grad_norm") or 0.0,
                        t_roll, t_train, m.get("peak_mem_gib")))
        if dist.rank == 0:
            last = int(g["steps"])
            if dv.get("every") and not os.path.exists(os.path.join(run_dir, "dev", "step_%05d.done" % last)):
                res = do_dev(last)
                write_text(os.path.join(run_dir, "dev", "step_%05d.done" % last), json.dumps(res))
                log("dev step %d: %s" % (last, json.dumps(res)))
            write_text(os.path.join(run_dir, "DONE"), json.dumps({"steps": last, "time": time.strftime("%F %T")}))
        return 0
    except BaseException:
        if dist.world > 1:
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            os._exit(1)
        raise
    finally:
        dist.close()


def compact(path: str) -> None:
    """Drop the token arrays of a finished step's records."""
    if not os.path.exists(path):
        return
    tmp = path + ".compact.tmp"
    with open(tmp, "w") as fo:
        for line in open(path):
            if line.strip():
                rec = json.loads(line)
                for t in rec["episode"].get("turns") or []:
                    for rep in t.get("replies") or []:
                        rep["n_prompt"] = len(rep.pop("prompt_token_ids", None) or [])
                        rep["n_completion"] = len(rep.pop("token_ids", None) or [])
                fo.write(json.dumps(rec) + "\n")
    os.replace(tmp, path.replace(".jsonl", ".compact.jsonl"))
    os.remove(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="api1 turn GRPO (see module docstring)")
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    return train(load_config(a.config, a.overrides))


if __name__ == "__main__":
    sys.exit(main())
