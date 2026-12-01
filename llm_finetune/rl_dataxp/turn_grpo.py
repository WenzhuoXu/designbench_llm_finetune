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
Refresh (states.refresh_steps) and dev reads (dev.every) run in the BACKGROUND on the same servers (rank 0 starts a
rollout process with the adapter of their step loaded under its own name; training goes on meanwhile; a restarted job
starts unfinished ones again, resumable by key):
  refresh k: the policy of that step plays fresh pool problems (states.refresh_*), its turn starts + sigma become
  segment k's pool; steps draw from the previous segment until it is ready (seg k/FIRST_STEP records the switch);
  dev step s: the dev problems at B dev.budget with evaluation sampling (dev/step_s.jsonl); Y = mean over problems of
  the mean over N in dev.ns of [feasible within N calls]; dev.step0_file is step 0's read. When the read of step
  dev.stop_step comes in and Y has not risen by dev.stop_se se over step 0 (paired bootstrap over problems), the run
  stops itself (STOPPED.json, exit 4) before its next step.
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
from shlex import quote as shlex_quote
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
    """trainer.train_on_samples with a per-token mask (the forced-close tokens carry no loss).
    kshot3 (12-01): a sample with 'adv_tok' carries a per-token advantage (its own weights included: 1 on parsed answer
    lines, .1 elsewhere, 0 on forced-close tokens); with 'lp_behav' (the sampler's per-token log-probs) each token's loss
    is weighted by min(exp(lp_train - lp_behav), grpo.is_cap), detached (the truncated importance weight of the
    trainer's policy against the sampler's; with one iteration the PPO ratio itself is identically 1)."""
    import torch
    g = cfg["grpo"]
    T = float(cfg["rollout"]["temperature"])
    mine = TR.shard_samples(samples, dist.world, dist.rank)
    n_tok = sum(sum(s["mask"]) for s in samples)
    stats = torch.zeros(7, dtype=torch.float64, device=policy.device)   # tokens pg kl logp clipped adv*tok samples
    isw = torch.zeros(4, dtype=torch.float64, device=policy.device)     # sum w, n, capped, sum |lp_train - lp_behav|
    is_cap = float(g.get("is_cap") or 2.0)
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
            if s.get("adv_tok") is not None:
                A = torch.tensor(s["adv_tok"], device=policy.device, dtype=torch.float32)
                pg = torch.maximum(-A * ratio, -A * torch.clamp(ratio, 1 - g["clip_eps_low"], 1 + g["clip_eps_high"]))
                if s.get("lp_behav") is not None:
                    lb = torch.tensor(s["lp_behav"], device=policy.device, dtype=torch.float32)
                    with torch.no_grad():
                        d_is = (lp.detach() - lb) * m
                        w = torch.clamp(torch.exp(d_is), max=is_cap)
                        if it == 0:
                            isw[0] += (w * m).sum().double()
                            isw[1] += m.sum().double()
                            isw[2] += ((torch.exp(d_is) > is_cap).float() * m).sum().double()
                            isw[3] += d_is.abs().sum().double()
                    pg = pg * w
                A = (A * m).sum() / max(1.0, float(m.sum()))
            else:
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
    dist.all_reduce_(isw)
    peak = torch.tensor([torch.cuda.max_memory_allocated(policy.device) / 2 ** 30 if cuda else 0.0],
                        dtype=torch.float64, device=policy.device)
    dist.all_reduce_(peak, op="max")
    t = max(1.0, float(stats[0]))
    return {"tokens": int(stats[0]), "pg": float(stats[1]) / t, "kl": float(stats[2]) / t if g["kl_coef"] else None,
            "logp_mean": float(stats[3]) / t, "clip_frac": float(stats[4]) / t, "adv_token_mean": float(stats[5]) / t,
            "trained_samples": int(stats[6]), "grad_norm": gn, "lr": sched.get_last_lr()[0], "skipped_update": False,
            "peak_mem_gib": round(float(peak[0]), 2) if cuda else None,
            "max_sample_tokens": max(len(s["prompt_ids"]) + len(s["completion_ids"]) for s in samples),
            "is_weight_mean": float(isw[0]) / max(1.0, float(isw[1])) if float(isw[1]) else None,
            "is_capped_frac": float(isw[2]) / max(1.0, float(isw[1])) if float(isw[1]) else None,
            "is_abs_logdiff_mean": float(isw[3]) / max(1.0, float(isw[1])) if float(isw[1]) else None}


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



# ------------------------------------------------------------------ checkpoints on the node, mirrored (11-29)
# Orchard $HOME is quota-bound and writes at a few MB/s under load (a 5.6 GB checkpoint stalled for an hour on
# 11-29); node-local /tmp writes at 2 GB/s but is gone when the job ends. With checkpoint.local_root, run_dir/ckpt is
# a symlink to <local_root>/<run>/ckpt; after every save rank 0 copies the newest complete checkpoint into one of two
# fixed slots under checkpoint.mirror_root/<run>/slot_{A,B} (rsync --inplace: the slots' space is held, never
# released), alternating, MIRROR_STEP written last; kept adapters (prune's keep rules) go to .../adapters/step_N. A
# job on a node without the run's local checkpoints restores the newest whole slot first.

def mirror_root_of(ck, run_dir):
    return os.path.join(ck["mirror_root"], os.path.basename(os.path.normpath(run_dir)))


def slot_step(slot):
    try:
        return int(open(os.path.join(slot, "MIRROR_STEP")).read().strip())
    except (OSError, ValueError):
        return None


def setup_local_ckpt(run_dir, ck, dist, log):
    import shutil
    local = os.path.join(ck["local_root"], os.path.basename(os.path.normpath(run_dir)), "ckpt")
    link = os.path.join(run_dir, "ckpt")
    if dist.rank == 0:
        os.makedirs(local, exist_ok=True)
        if os.path.islink(link):
            if os.path.realpath(link) != os.path.realpath(local):
                os.remove(link)
                os.symlink(local, link)
        elif os.path.isdir(link):
            raise SystemExit("%s is a directory: a run begun without checkpoint.local_root keeps its checkpoints there"
                             % link)
        else:
            os.symlink(local, link)
        if TR.latest_ckpt(run_dir) is None and ck.get("persist"):
            restore_persisted(run_dir, ck, local, log)
        if TR.latest_ckpt(run_dir) is None and ck.get("mirror_root"):
            root = mirror_root_of(ck, run_dir)
            have = [(slot_step(x), x) for x in (os.path.join(root, "slot_A"), os.path.join(root, "slot_B"))]
            have = [h for h in have if h[0] is not None]
            if have:
                n, slot = max(have)
                dst = os.path.join(local, "step_%05d" % n)
                tmp = dst + ".restore"
                shutil.rmtree(tmp, ignore_errors=True)
                subprocess.run(["cp", "-r", slot, tmp], check=True)
                if os.path.exists(os.path.join(tmp, "MIRROR_STEP")):
                    os.remove(os.path.join(tmp, "MIRROR_STEP"))
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                os.replace(tmp, dst)
                log("restored checkpoint %d from the mirror %s" % (n, slot))
    dist.barrier()


def adapter_dir(run_dir, ck, step):
    """Step `step`'s adapter: the node's checkpoint, else the mirrored copy of a kept adapter, else None."""
    p = os.path.join(TR.ckpt_dir(run_dir, step), "adapter")
    if os.path.exists(os.path.join(p, "adapter_model.safetensors")):
        return os.path.abspath(p)
    if ck.get("local_root"):
        e = os.path.join(local_run_dir(ck, run_dir), "extra_adapters", "step_%05d" % step, "adapter")
        if os.path.exists(os.path.join(e, "adapter_model.safetensors")):
            return e
    if ck.get("mirror_root"):
        q = os.path.join(mirror_root_of(ck, run_dir), "adapters", "step_%05d" % step, "adapter")
        if os.path.exists(os.path.join(q, "adapter_model.safetensors")):
            return q
    return None


def start_mirror(run_dir, ck, step, cfg, log, prev):
    """rank 0: copy checkpoint `step` into the older slot in the background (skipped while the last copy runs)."""
    if not ck.get("mirror_root") or not ck.get("local_root"):
        return prev
    if prev is not None and prev.poll() is None:
        log("mirror: the copy of an earlier checkpoint is still running; checkpoint %d not mirrored" % step)
        return prev
    import shlex
    root = mirror_root_of(ck, run_dir)
    slots = [os.path.join(root, "slot_A"), os.path.join(root, "slot_B")]
    st = [slot_step(x) for x in slots]
    target = slots[0] if st[0] is None else slots[1] if st[1] is None else slots[0] if st[0] < st[1] else slots[1]
    src = os.path.realpath(TR.ckpt_dir(run_dir, step))
    q = shlex.quote
    cmd = ("mkdir -p %s && rm -f %s/MIRROR_STEP && rsync -a --inplace --delete %s/ %s/ && echo %d > %s/MIRROR_STEP.tmp "
           "&& mv %s/MIRROR_STEP.tmp %s/MIRROR_STEP" % (q(target), q(target), q(src), q(target), step, q(target),
                                                       q(target), q(target)))
    c = cfg["checkpoint"]
    keep = step > 0 and (step in set(c.get("keep_adapter_steps") or []) or bool(
        c.get("keep_adapter_every") and step % int(c["keep_adapter_every"]) == 0))
    if keep:
        ad = os.path.join(root, "adapters", "step_%05d" % step)
        cmd += " && mkdir -p %s && rsync -a %s/adapter %s/" % (q(ad), q(src), q(ad))
    lg = open(os.path.join(run_dir, "logs", "mirror.log"), "a")
    lg.write("[%s] step %d -> %s%s\n" % (time.strftime("%F %T"), step, target, " (+ adapter)" if keep else ""))
    lg.flush()
    return subprocess.Popen(["bash", "-c", cmd + " && echo MIRROR_OK %d" % step], stdout=lg, stderr=subprocess.STDOUT,
                            start_new_session=True)


# ------------------------------------------------------------------ one persistent checkpoint in fixed slots (11-29)
# checkpoint.persist = {slots: [files], meta: path, label: str, every: N, margin_min: 45, copy_meta: path}: every N
# steps, and before the job's time limit (the step after which another step would end within margin_min of it), the
# newest checkpoint goes into the slot files through api1_persist (in place, sha1-verified, meta last), with bf16
# copies of the adapters unfinished background jobs need. A job on a node without the run's checkpoints restores it.

def local_run_dir(ck, run_dir):
    return os.path.join(ck["local_root"], os.path.basename(os.path.normpath(run_dir)))


def persist_sets(ck):
    """[(slot files, meta)]: checkpoint.persist.sets = [{slots, meta}, ...] (written in turn, the set without a valid
    checkpoint or the older one first), or one set from checkpoint.persist.slots / .meta."""
    pc = ck["persist"]
    if pc.get("sets"):
        return [(list(x["slots"]), x["meta"]) for x in pc["sets"]]
    return [(list(pc["slots"]), pc["meta"])]


def meta_step(meta, label):
    """The step a set's meta holds (None: missing, being written, or another label's)."""
    try:
        parts = open(meta).read().split()
    except OSError:
        return None
    if len(parts) < 5 or parts[1] == "WRITING" or parts[0] != label:
        return None
    return int(parts[1])


def persist_target(ck):
    st = [meta_step(m, ck["persist"]["label"]) for _, m in persist_sets(ck)]
    return st.index(None) if None in st else st.index(min(st))


def persist_cmd(ck, i):
    slots, meta = persist_sets(ck)[i]
    return ["--slots"] + slots + ["--meta", meta, "--label", ck["persist"]["label"]]


def restore_persisted(run_dir, ck, local, log):
    """rank 0, before resume: the newest set's checkpoint into the node's checkpoint dir (and its extra adapters);
    the older set when the newer one fails its sha1."""
    pc = ck.get("persist")
    if not pc:
        return False
    sets = persist_sets(ck)
    st = [meta_step(m, pc["label"]) for _, m in sets]
    order = sorted((i for i in range(len(sets)) if st[i] is not None), key=lambda i: -st[i])
    for i in order:
        rc = subprocess.run([sys.executable, "-m", "llm_finetune.rl_dataxp.api1_persist", "restore"] + persist_cmd(ck, i) +
                            ["--dest", local, "--extra-dest", os.path.join(local_run_dir(ck, run_dir), "extra_adapters"),
                             "--work", local_run_dir(ck, run_dir)], cwd=REPO_ROOT).returncode
        if rc == 0:
            log("restored the persistent checkpoint of step %d (%s) into %s" % (st[i], sets[i][1], local))
            return True
        log("restore from %s (step %d) failed (rc %d)" % (sets[i][1], st[i], rc))
    if order:
        raise RuntimeError("no persistent set could be restored (%s)" % [m for _, m in sets])
    return False


def job_deadline():
    """The epoch time at which this Slurm job is killed, or None."""
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%e"], capture_output=True, text=True, timeout=60).stdout.strip()
        return time.mktime(time.strptime(out, "%Y-%m-%dT%H:%M:%S"))
    except Exception:                                   # noqa: BLE001
        return None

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
        if cfg["checkpoint"].get("local_root"):
            for sub in ("rollouts", "dev", "pool", "logs"):
                os.makedirs(os.path.join(local_run_dir(cfg["checkpoint"], run_dir), sub), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "dev"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "pool"), exist_ok=True)
    dist.barrier()
    sp = os.path.join(run_dir, "STOPPED.json")
    if os.path.exists(sp) and not cfg["guards"].get("ignore_stopped"):
        raise SystemExit("run stopped earlier: %s" % open(sp).read())
    fp = fingerprint(cfg)
    ck = cfg["checkpoint"]
    if ck.get("local_root"):
        setup_local_ckpt(run_dir, ck, dist, log)
    mirror_p = None
    persist_p = [None, None]                          # (process, step) of an in-flight persistent write
    big = local_run_dir(ck, run_dir) if ck.get("local_root") else run_dir   # rollouts, episodes, background logs
    deadline = job_deadline() if dist.rank == 0 else None
    step_times = []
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
        if dist.rank == 0:
            mirror_p = start_mirror(run_dir, ck, 0, cfg, log, mirror_p)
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

    def base_dev():
        """Step 0's dev read: dev.step0_file, one file or a list; the files present when a dev read comes in are
        averaged per problem (a second base run, when there is one, narrows the comparison)."""
        files = dv.get("step0_file") or []
        files = [files] if isinstance(files, str) else list(files)
        reads = [dev_read(f, dv["ns"]) for f in files if os.path.exists(f)]
        if not reads:
            return None, 0
        keys = set.intersection(*[set(x) for x in reads])
        return {k: [sum(x[k][i] for x in reads) / len(reads) for i in range(len(dv["ns"]))] for k in keys}, len(reads)

    bg = {}            # background jobs of rank 0 (dev reads, refreshes): name -> {kind, step, k, proc, log, tries}

    def seg_dir(k):
        return os.path.join(run_dir, "pool", "seg%d" % k)

    def segment(step):
        """(segment, its first step, state files, sigma files): the newest refresh segment whose states are ready.
        A refresh runs in the background from its step on; until its DONE marker appears the previous segment's
        states are drawn (the first step that draws from a segment is written to its FIRST_STEP)."""
        k = 0
        for j, x in enumerate(refresh, 1):
            if x <= step and os.path.exists(os.path.join(seg_dir(j), "DONE")):
                k = j
        if k == 0:
            return 0, 0, list(S["files"]), list(S["sigma_files"])
        d = seg_dir(k)
        fs = os.path.join(d, "FIRST_STEP")
        if not os.path.exists(fs):
            write_text(fs, str(step))
        return k, int(open(fs).read().strip()), [os.path.join(d, "states.jsonl")], [os.path.join(d, "sigma.jsonl")]

    def publish(step):
        name = "policy_s%05d" % step
        vllm_admin.wait_ready(r["servers"], r["server_wait_s"])
        vllm_admin.publish(r["servers"], name, os.path.abspath(os.path.join(TR.ckpt_dir(run_dir, step), "adapter")))
        return name

    def load_named(name, step):
        """Load step `step`'s adapter under its own name (not a policy_s name: publish() never unloads it)."""
        vllm_admin.wait_ready(r["servers"], r["server_wait_s"])
        path = adapter_dir(run_dir, ck, step)
        if path is None:
            raise RuntimeError("no adapter of step %d (node checkpoint or mirror)" % step)
        for u in r["servers"]:
            vllm_admin.load_adapter(u, name, path)

    def sim_env():
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.update({k2: str(v) for k2, v in (cfg["harness"].get("env") or {}).items()})
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        return env

    def launch(kind, step, k=None):
        """rank 0: start a dev read (kind 'dev', the adapter of `step`) or refresh k (the adapter of `step`) as a
        background process on the same servers; resumable by episode key, so a relaunch continues it."""
        import shlex
        name = "dev_s%05d" % step if kind == "dev" else "refresh%d_s%05d" % (k, step)
        load_named(name, step)
        py = shlex.quote(r["python"])
        if kind == "dev":
            out = os.path.join(big, "dev", "step_%05d.jsonl" % step)
            eps = [{"key": "dev%05d/r1/%s" % (step, rr["spec"]["problem_id"]), "group": "dev%05d/r1" % step, "member": 1,
                    "variant": rr["variant"], "spec": rr["spec"], "seed": None, "server": j % n_servers}
                   for j, rr in enumerate(read_jsonl([dv["problems"]]))]
            argv = harness_argv(cfg, int(dv["budget"]), dv["top_p"], dv["top_k"], False)
            temp, label, workers = dv["temperature"], "dev%05d" % step, int(dv.get("workers") or 24)
        else:
            d = seg_dir(k)
            os.makedirs(d, exist_ok=True)
            os.makedirs(os.path.join(big, "pool", "seg%d" % k), exist_ok=True)
            out = os.path.join(big, "pool", "seg%d" % k, "episodes.jsonl")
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
                    eps.append({"key": "refresh%d/r1/%s" % (k, spec["problem_id"]), "group": "refresh%d/r1" % k,
                                "member": 1, "variant": v, "spec": spec, "seed": None, "server": j % n_servers})
                    j += 1
            argv = harness_argv(cfg, 20, r["top_p"], r["top_k"], False)
            temp, label, workers = r["temperature"], "refresh%d" % k, int(S.get("refresh_rollout_workers") or 24)
        req = {"script": cfg["harness"]["script"], "harness_argv": argv, "servers": r["servers"], "model": name,
               "policy_label": label, "temperature": temp, "turns": 20, "inject": {}, "require_token_ids": False,
               "workers": workers, "env": {}, "episodes": eps, "disk_full_wait_min": wait_min}
        rq = out.replace(".jsonl", ".request.json")
        write_text(rq, json.dumps(req))
        cmd = "%s -m llm_finetune.rl_dataxp.rollout run --request %s --out %s" % (py, shlex.quote(rq), shlex.quote(out))
        if kind == "refresh":
            d = seg_dir(k)
            code = cfg["harness"]["argv"][cfg["harness"]["argv"].index("--code") + 1]
            cmd += (" && %s -m llm_finetune.rl_dataxp.api1_states states --episodes %s --problems %s --out %s"
                    % (py, shlex.quote(out), shlex.quote(S["refresh_problems"]), shlex.quote(os.path.join(d, "states.jsonl"))))
            cmd += (" && %s -m llm_finetune.rl_dataxp.api1_states sigma --script %s --code %s --states %s --workers %d "
                    "--out %s%s" % (py, shlex.quote(cfg["harness"]["script"]), shlex.quote(code),
                                    shlex.quote(os.path.join(d, "states.jsonl")), int(S["refresh_workers"]),
                                    shlex.quote(os.path.join(d, "sigma.jsonl")),
                                    " --open-rules" if "--open-rules" in cfg["harness"]["argv"] else ""))
        lg = os.path.join(big, "logs", "bg_%s.log" % name)
        proc = subprocess.Popen(["bash", "-c", cmd], env=sim_env(), cwd=REPO_ROOT, stdout=open(lg, "a"),
                                stderr=subprocess.STDOUT, start_new_session=True)
        tries = (bg.get(name) or {}).get("tries", 0) + 1
        bg[name] = {"kind": kind, "step": step, "k": k, "proc": proc, "log": lg, "tries": tries, "out": out}
        log("background %s started (step %d%s, %d episodes, %d workers, try %d)" % (
            name, step, "" if k is None else ", segment %d" % k, len(eps), workers, tries))

    def poll():
        """rank 0: finish the background jobs that ended; a failed one is started again (twice at most)."""
        for name, b in list(bg.items()):
            rc = b["proc"].poll()
            if rc is None:
                continue
            del bg[name]
            for u in r["servers"]:
                vllm_admin.unload_adapter(u, name)
            if rc != 0:
                log("background %s exited %d (see %s)" % (name, rc, b["log"]))
                if b["tries"] >= 3:
                    raise RuntimeError("background %s failed 3 times" % name)
                bg[name] = {"tries": b["tries"]}
                launch(b["kind"], b["step"], b["k"])
                continue
            if b["kind"] == "dev":
                base, nb = base_dev()
                res = dev_compare(dev_read(b["out"], dv["ns"]), base) if base is not None else {"n": 0}
                res["read_step"], res["base_runs"] = b["step"], nb
                if os.path.realpath(b["out"]) != os.path.realpath(os.path.join(run_dir, "dev", os.path.basename(b["out"]))):
                    import shutil
                    shutil.copy2(b["out"], os.path.join(run_dir, "dev", os.path.basename(b["out"])))   # ~10 MB
                write_text(os.path.join(run_dir, "dev", "step_%05d.done" % b["step"]), json.dumps(res))
                log("dev step %d: %s" % (b["step"], json.dumps(res)))
            else:
                write_text(os.path.join(seg_dir(b["k"]), "DONE"), time.strftime("%F %T"))
                log("refresh %d (adapter of step %d) done" % (b["k"], b["step"]))

    def persist_now(step, wait):
        """rank 0: write checkpoint `step` into the persistent slots (with bf16 copies of the adapters unfinished
        background jobs need; without them when that does not fit). wait: block and require PERSIST_OK."""
        pc = ck["persist"]
        p0 = persist_p[0]
        if p0 is not None and p0.poll() is None:
            if not wait:
                log("persist: the write of step %d is still running; step %d not written" % (persist_p[1], step))
                return
            p0.wait()
        extra = []
        for b in bg.values():
            if b.get("step") is not None and b.get("proc") is not None and b["proc"].poll() is None:
                ad = adapter_dir(run_dir, ck, b["step"])
                if ad and "step_%05d=%s" % (b["step"], ad) not in extra:
                    extra.append("step_%05d=%s" % (b["step"], ad))
        ti = persist_target(ck)
        tmeta = persist_sets(ck)[ti][1]
        base = [sys.executable, "-m", "llm_finetune.rl_dataxp.api1_persist", "write",
                "--ckpt", os.path.realpath(TR.ckpt_dir(run_dir, step)), "--step", str(step)] + persist_cmd(ck, ti) + [
                "--work", big, "--copy-meta", pc.get("copy_meta") or os.path.join(run_dir, "persist.meta")]
        if pc.get("drop_meta") and not os.path.exists(tmeta):
            base += ["--drop-meta"] + list(pc["drop_meta"])
        lgp = os.path.join(big, "logs", "persist.log")
        cmd = base + (["--extra"] + extra[:1] if extra else [])
        if not wait:
            fallback = " || ([ $? -eq 3 ] && %s)" % " ".join(shlex_quote(x) for x in base) if extra else ""
            sh = " ".join(shlex_quote(x) for x in cmd) + fallback
            persist_p[0] = subprocess.Popen(["bash", "-c", sh], cwd=REPO_ROOT, stdout=open(lgp, "a"),
                                            stderr=subprocess.STDOUT, start_new_session=True)
            persist_p[1] = step
            log("persist: writing step %d into %s in the background%s" % (step, tmeta, " (+ %s)" % extra[0] if extra else ""))
            return
        t = time.time()
        rc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=open(lgp, "a"), stderr=subprocess.STDOUT).returncode
        if rc == 3 and extra:
            rc = subprocess.run(base, cwd=REPO_ROOT, stdout=open(lgp, "a"), stderr=subprocess.STDOUT).returncode
        if rc != 0:
            raise RuntimeError("persistent write of step %d failed (rc %d, see %s)" % (step, rc, lgp))
        log("persist: step %d written and verified in %.0f s (%s: %s)" % (step, time.time() - t, tmeta,
                                                                        open(tmeta).read().strip()))

    def schedule(step):
        """rank 0: start the dev reads and refreshes due by `step` (also those a stopped job left unfinished)."""
        every = int(dv.get("every") or 0)
        if every:
            for s in range(every, step + 1, every):
                if not os.path.exists(os.path.join(run_dir, "dev", "step_%05d.done" % s)) and "dev_s%05d" % s not in bg \
                        and adapter_dir(run_dir, ck, s) is not None:
                    launch("dev", s)
        for j, x in enumerate(refresh, 1):
            if x <= step and not os.path.exists(os.path.join(seg_dir(j), "DONE")) and \
                    not any(b.get("kind") == "refresh" and b.get("k") == j for b in bg.values()):
                launch("refresh", x, j)

    def stop_reason():
        p = os.path.join(run_dir, "dev", "step_%05d.done" % int(dv["stop_step"]))
        if not os.path.exists(p):
            return None
        dres = json.load(open(p))
        if dres.get("n") and dres["diff"] < float(dv["stop_se"]) * dres["se"]:
            return ("dev Y %.3f (adapter of step %d) vs step 0 %.3f: diff %+.3f < %.1f se (%.3f)" % (
                dres["Y"], int(dv["stop_step"]), dres["Y0"], dres["diff"], float(dv["stop_se"]), dres["se"]))
        return None

    pool_cache = {}
    try:
        for step in range(start, int(g["steps"])):
            t0 = time.time()
            err, stop, k = None, None, None
            if dist.rank == 0:
                try:
                    poll()
                    stop = stop_reason()
                    if not stop:
                        schedule(step)
                        k, seg0, sfiles, gfiles = segment(step)
                        if k not in pool_cache:
                            pool_cache[k] = load_pool(sfiles, gfiles, S["families"], S["skip_long"])
                            log("pool segment %d (from step %d): %s states" % (
                                k, seg0, {f: len(v) for f, v in sorted(pool_cache[k].items())}))
                        states = draw_states(pool_cache[k], cfg, step, seg0)
                        eps = turn_episodes(states, cfg, step, n_servers)
                        name = publish(step)
                        req = {"script": cfg["harness"]["script"],
                               "harness_argv": harness_argv(cfg, 20, r["top_p"], r["top_k"], True),
                               "servers": r["servers"], "model": name, "policy_label": name,
                               "temperature": r["temperature"], "turns": 20, "inject": {}, "require_token_ids": False,
                               "workers": r["workers"], "env": {}, "episodes": eps, "disk_full_wait_min": wait_min}
                        path = os.path.join(big, "rollouts", "step_%05d.jsonl" % step)
                        run_rollout(cfg, req, path.replace(".jsonl", ".request.json"), path)
                        recs = load_records(path, [e["key"] for e in eps])
                        crashed = sum(1 for x in recs if x["episode"].get("crashed"))
                        if crashed > float(r["max_crash_frac"]) * len(recs):
                            raise RuntimeError("step %d: %d of %d samples crashed" % (step, crashed, len(recs)))
                        poll()
                except Exception as e:                       # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    err = "%s: %s" % (type(e).__name__, e)
            err, stop, k = dist.broadcast_object((err, stop, k))
            if err:
                raise RuntimeError("step %d failed on rank 0: %s" % (step, err))
            if stop:
                if dist.rank == 0:
                    for b in bg.values():
                        if "proc" in b and b["proc"].poll() is None:
                            os.killpg(b["proc"].pid, 15)
                    write_text(sp, json.dumps({"step": step, "reason": stop}))
                    log("STOPPED before step %d: %s" % (step, stop))
                dist.barrier()
                return 4
            keys = dist.broadcast_object([e["key"] for e in eps] if dist.rank == 0 else None)
            path = os.path.join(big, "rollouts", "step_%05d.jsonl" % step)
            recs = load_records(path, keys)
            t_roll = time.time() - t0
            samples, sstats = build_samples(recs, float(cfg["reward"]["k_cost"]))
            t1 = time.time()
            tstats = train_masked(policy, samples, dist, cfg, opt, sched)
            t_train = time.time() - t1
            m = {"step": step, "segment": k, **sstats, **tstats, "t_rollout": round(t_roll, 1),
                 "t_train": round(t_train, 1), "time": time.strftime("%F %T"),
                 "background": sorted(bg) if dist.rank == 0 else None}
            t2 = time.time()
            TR.save_ckpt(run_dir, step + 1, policy, opt, sched, dist, {"fingerprint": fp}, wait_min, log)
            m["t_ckpt"] = round(time.time() - t2, 1)
            if dist.rank == 0:
                mirror_p = start_mirror(run_dir, ck, step + 1, cfg, log, mirror_p)
                retry_when_full(lambda: TR.append_metrics(run_dir, m), "metrics.jsonl", wait_min, log)
                retry_when_full(lambda: TR.prune_ckpts(run_dir, cfg, step + 1), "ckpt prune", wait_min, log)
                if r.get("keep_full_every") and step % int(r["keep_full_every"]):
                    compact(path)
                log("step %d | r %.3f V %.3f k %.2f | feas %.3f refused %.3f nocommit %.3f | call %.3f cached %.3f | "
                    "groups %d (%d zero-var) samples %d tok %s | pg %.4f kl %s gn %.3f | roll %.0fs train %.0fs | peak %s GiB"
                    " | bg %s" % (
                        step, m["reward_mean"], m["V_mean"], m["charged_mean"], m["feasible_rate"], m["refused_rate"],
                        m["no_commit_rate"], m["call_rate"], m["cached_rate"], m["groups"], m["groups_zero_var"],
                        m["train_samples"], m.get("tokens"), m.get("pg") or 0.0, m.get("kl"), m.get("grad_norm") or 0.0,
                        t_roll, t_train, m.get("peak_mem_gib"), ",".join(m["background"] or []) or "-"))
            step_times.append(time.time() - t0)
            pause = None
            if dist.rank == 0 and ck.get("persist"):
                pc = ck["persist"]
                est = sorted(step_times)[len(step_times) // 2] if step_times else 3600.0
                near = deadline is not None and time.time() + 1.25 * est + 60 * float(pc.get("margin_min", 45)) > deadline
                last_step = step + 1 >= int(g["steps"])
                if near and not last_step:
                    persist_now(step + 1, wait=True)
                    pause = "the next step would end within %.0f min of the job's time limit" % float(pc.get("margin_min", 45))
                elif (step + 1) % int(pc.get("every", 4)) == 0 and not last_step:
                    persist_now(step + 1, wait=False)
            pause = dist.broadcast_object(pause)
            if pause:
                if dist.rank == 0:
                    for b in bg.values():
                        if "proc" in b and b["proc"].poll() is None:
                            os.killpg(b["proc"].pid, 15)
                    write_text(os.path.join(run_dir, "PAUSED.json"), json.dumps({
                        "job": os.environ.get("SLURM_JOB_ID"), "after_step": step, "resume_at": step + 1,
                        "reason": pause, "time": time.strftime("%F %T")}))
                    log("PAUSED after step %d: %s; the persistent checkpoint holds step %d" % (step, pause, step + 1))
                dist.barrier()
                return 5
        if dist.rank == 0:
            last = int(g["steps"])
            schedule(last)                                   # the final dev read, and anything unfinished
            while bg or (mirror_p is not None and mirror_p.poll() is None):
                poll()
                time.sleep(30)
            if ck.get("persist"):
                persist_now(last, wait=True)
            stop = stop_reason()
            write_text(os.path.join(run_dir, "DONE"), json.dumps({"steps": last, "time": time.strftime("%F %T"),
                                                                 "stop_rule": stop}))
        dist.barrier()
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
