"""kshot3, colocated on one Orchard 4-GPU node (coordinator's build order 12-01, C1 + C2): generation and training take
turns on the same GPUs. The method is unchanged (prompts, seeds, sampler, scoring, per-token advantages, truncated IS
cap 2, AdamW lr 2e-5 constant, one step per update, the run's t_start budget).

  gen    one process, GPUs 0..TP-1: one vLLM engine, tensor parallel TP, CUDA graphs on with the three O2 TP fusion passes
         off (kshot3_rollout.TP_PASSES_OFF), gpu_memory_utilization GMU (0.85), max_num_seqs 256 (all samples in one wave),
         enable_sleep_mode. Start: engine init, sleep (level 1), CTL/ENGINE_ASLEEP; wait for CTL/TRAINER_READY. Per
         update U: wait for upd_{U-1}/DONE, wake, sample with the previous adapter under a new LoRA int id (U),
         score, apply the stop rules, sleep, write upd_U/samples.done.
         Fallbacks: graph capture fails at start -> the engine is built eager; sleep or wake raises -> from then on a
         fresh engine subprocess per update (kshot3_rollout.py, killed if it does not exit after writing its output).
  train  torchrun, 4 ranks on the same GPUs: waits for CTL/ENGINE_ASLEEP, loads the policy (adapter + AdamW state of the
         newest finished update), moves base weights, LoRA and Adam state to pinned CPU memory, empty_cache,
         CTL/TRAINER_READY. Per update U: wait for upd_U/samples.done, move back, turn_grpo.train_masked (samples sharded
         over the ranks), rank 0 saves upd_U/adapter + optimizer.pt + train.json, move to pinned CPU, empty_cache,
         upd_U/DONE.
Resume: the first update without DONE (optimizer.pt of the update before). Time limit: HOURS since RUN/t_start; an
update is not begun when the last one's duration would end past it.

    python kshot3_coloc.py gen --rundir RUN --ctl CTL --model M --pool POOL --adapter-in A [--tp 4] [--hours 24]
    torchrun --nproc_per_node 4 kshot3_coloc.py train --rundir RUN --ctl CTL --model M --config CFG --adapter-in A
Check mode (--max-updates K, --prompts-per-update P, --budget B, --answer-tokens T) for a short run of the same path.
"""
import argparse
import json
import os
import signal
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


# job 178718: at 0.92 the engine's wake ran out of memory next to the offloaded trainer's ~7.8 GB per GPU (CUDA
# context, NCCL, allocator residue); 0.85 leaves ~12 GB for it
GMU = 0.85
CTL = {"dir": None}       # this job's control directory: its STOP is the in-job signal between gen and train


def stop(run, why, final=True):
    """End the loop: CTL/STOP for this job's processes; RUN/STOP too when the run itself is over (a stop rule, the time
    budget), so a later job does not restart it."""
    with open(os.path.join(CTL["dir"], "STOP"), "w") as f:
        f.write(why + "\n")
    if final:
        with open(os.path.join(run, "STOP"), "w") as f:
            f.write(why + "\n")
    log(run, "RL loop ended: %s" % why)


def stopped():
    return os.path.exists(os.path.join(CTL["dir"], "STOP"))


def wait_for(path, run, poll=10):
    while not os.path.exists(path):
        if stopped():
            return False
        time.sleep(poll)
    return True


# ------------------------------------------------------------------ gen

def release(llm):
    """Shut an in-process engine down so its GPU memory comes back (the fallback path after a sleep / wake error)."""
    import gc
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:                                            # noqa: BLE001
        pass
    del llm
    gc.collect()
    time.sleep(20)


def pool_updates(pool):
    """How many updates the pool fills under kshot3_build.select's quota per family (select takes prompts
    (u-1)*q .. u*q-1 of each family and stops the run when one falls short)."""
    import collections
    import kshot3_build
    n = collections.Counter(json.loads(l)["variant"] for l in open(pool, encoding="utf-8") if l.strip())
    return min(n[f] // q for f, q in kshot3_build.QUOTA.items())


def pool_stop(run, u, pool):
    """The run's end when update u has no prompts left (coordinator 12-01: 992 prompts = 31 updates; kshot3 ends after
    update 31). A real stop: the text starts with 'stop rule', which the keep loop and the kshot4 chain read as the run
    being over."""
    n = pool_updates(pool)
    if u <= n:
        return False
    stop(run, "stop rule: pool exhausted after update %d (the pool fills %d updates)" % (u - 1, n))
    return True


def gen(a):
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from kshot3_rollout import TP_PASSES_OFF, LAST, make_llm, render_prompts, rollout
    import kshot3_build
    tok = AutoTokenizer.from_pretrained(a.model)
    os.makedirs(a.ctl, exist_ok=True)
    if not a.max_updates and pool_stop(a.run, first_open(a.run), a.pool):   # before an engine is started
        return
    t0 = time.time()
    mode = {"graphs": True, "sleep": True}
    try:
        llm = make_llm(a.model, a.tp, 256, GMU, False, enable_sleep_mode=True, compilation_config=TP_PASSES_OFF)
    except Exception as e:                                       # noqa: BLE001
        log(a.run, "coloc gen: graph engine failed (%s): starting eager" % str(e)[:200])
        import gc
        gc.collect()
        mode["graphs"] = False
        llm = make_llm(a.model, a.tp, 256, GMU, True, enable_sleep_mode=True, compilation_config=TP_PASSES_OFF)
    log(a.run, "coloc gen: engine ready %.0f s (TP %d, graphs %s, sleep mode on)" % (time.time() - t0, a.tp,
                                                                                   "on" if mode["graphs"] else "off"))
    try:
        t1 = time.time()
        llm.sleep(level=1)
        log(a.run, "coloc gen: engine asleep (%.0f s)" % (time.time() - t1))
    except Exception as e:                                       # noqa: BLE001
        log(a.run, "coloc gen: sleep failed (%s): engine subprocess per update" % str(e)[:200])
        mode["sleep"] = False
        release(llm)
        llm = None
    open(os.path.join(a.ctl, "ENGINE_ASLEEP"), "w").close()
    if not wait_for(os.path.join(a.ctl, "TRAINER_READY"), a.run):
        return
    t_start = float(open(os.path.join(a.run, "t_start")).read().strip())
    u0 = first_open(a.run)
    u, last_min, n_done = u0, 0.0, 0
    while not stopped():
        if a.max_updates and n_done >= a.max_updates:
            stop(a.run, "check: %d updates done" % n_done, final=False)
            return
        if u > u0 or os.path.exists(os.path.join(ud(a.run, u - 1), "adapter", "adapter_model.safetensors")):
            prev = os.path.join(ud(a.run, u - 1), "adapter")
        else:
            prev = a.adapter_in
        el = time.time() - t_start
        if el + last_min * 60 > a.hours * 3600:
            stop(a.run, "time: %.0f min elapsed, the last update took %.0f min" % (el / 60, last_min))
            return
        D = ud(a.run, u)
        os.makedirs(D, exist_ok=True)
        t1 = time.time()
        if os.path.exists(os.path.join(D, "samples.done")) and os.path.exists(os.path.join(D, "stats.json")):
            # a job that ended after this update's rollouts and score (same adapter, same seed: the same data): the
            # trainer takes them as they are; the engine stays asleep
            log(a.run, "update %d: rollouts and samples from the previous job reused (adapter %s)" % (u, prev))
            if not wait_for(os.path.join(D, "DONE"), a.run, 15):
                return
            last_min = (time.time() - t1) / 60
            n_done += 1
            tr = json.load(open(os.path.join(D, "train.json")))
            log(a.run, "update %d END (%.0f min, rollouts reused): train %.1f min | trainer peak %s GiB%s" % (
                u, last_min, tr["t_train"] / 60, tr.get("peak_mem_gib"),
                (" | KL to kshot2 (k3) %.5f, mean log-ratio %.5f, step KL (k3) %.6f on %d tokens of %d samples" % (
                    tr["kl_ref_k3"], tr["kl_ref_mean_logratio"], tr["kl_step_k3"], tr["kl_tokens"], tr["kl_samples"])
                 if "kl_ref_k3" in tr else "")))
            u += 1
            continue
        if not a.max_updates and pool_stop(a.run, u, a.pool):
            return
        log(a.run, "update %d START (adapter in %s)" % (u, prev))
        try:
            kshot3_build.select(argparse.Namespace(select=a.pool, update=u, out=os.path.join(D, "prompts.jsonl")))
        except SystemExit as e:                                  # a family short of prompts: the run's end, not a crash
            stop(a.run, "stop rule: pool exhausted at update %d (%s)" % (u, e))
            return
        P = [json.loads(l) for l in open(os.path.join(D, "prompts.jsonl"), encoding="utf-8") if l.strip()]
        if a.prompts_per_update:
            P = P[:a.prompts_per_update]
            with open(os.path.join(D, "prompts.jsonl"), "w", encoding="utf-8") as fo:
                for p in P:
                    fo.write(json.dumps(p, ensure_ascii=False) + "\n")
        times = {}
        if mode["sleep"]:
            try:
                tw = time.time()
                llm.wake_up()
                times["wake_s"] = round(time.time() - tw, 1)
            except Exception as e:                               # noqa: BLE001
                log(a.run, "coloc gen: wake failed (%s): engine subprocess per update" % str(e)[:200])
                mode["sleep"] = False
                release(llm)
                llm = None
        if mode["sleep"]:
            LAST.clear()
            C, n_tok = rollout(llm, LoRARequest("kshot3_u%d" % u, u, prev), tok, P, render_prompts(tok, P), u, 8,
                               a.budget, a.answer_tokens, os.path.join(D, "rollouts.jsonl"), t1)
            times.update(LAST)
        else:
            C, n_tok, sub = subprocess_rollout(a, D, prev, u, mode)
            times.update(sub)
        open(os.path.join(D, "rollouts.done"), "w").close()
        log(a.run, "update %d rollouts: %d samples | %s | completion tokens %d | think %.1f min, answer %.1f min" % (
            u, 8 * len(P), dict(C), n_tok, times.get("think_s", 0) / 60, times.get("answer_s", 0) / 60))
        ts = time.time()
        env = dict(os.environ, CON1_LIB=HERE, CUDA_VISIBLE_DEVICES="")
        r = subprocess.run([sys.executable, os.path.join(HERE, "kshot3_score.py"), "--prompts",
                            os.path.join(D, "prompts.jsonl"), "--rollouts", os.path.join(D, "rollouts.jsonl"),
                            "--model", a.model, "--out", os.path.join(D, "samples.jsonl"), "--stats",
                            os.path.join(D, "stats.json")], env=env, capture_output=True, text=True)
        open(os.path.join(D, "score.log"), "w").write(r.stdout + r.stderr)
        times["score_s"] = round(time.time() - ts, 1)
        if r.returncode != 0:
            stop(a.run, "score failed at update %d: %s" % (u, r.stderr[-300:]), final=False)
            return
        log(a.run, "update %d score: %s" % (u, [l for l in r.stdout.splitlines() if l.startswith("SCORE")][0]))
        s = json.load(open(os.path.join(D, "stats.json")))
        if u == 1 and s["mixed_group_share"] < 0.25:
            stop(a.run, "stop rule at update 1: no signal: mixed group share %.3f < .25" % s["mixed_group_share"])
            return
        if s["unparseable_share"] > 0.10:
            stop(a.run, "stop rule at update %d: unparseable share %.3f > .10" % (u, s["unparseable_share"]))
            return
        if mode["sleep"]:
            try:
                tw = time.time()
                llm.sleep(level=1)
                times["sleep_s"] = round(time.time() - tw, 1)
            except Exception as e:                               # noqa: BLE001
                log(a.run, "coloc gen: sleep failed (%s): engine subprocess per update" % str(e)[:200])
                mode["sleep"] = False
                release(llm)
                llm = None
        json.dump(times, open(os.path.join(D, "gen_times.json"), "w"))
        open(os.path.join(D, "samples.done"), "w").close()
        if not wait_for(os.path.join(D, "DONE"), a.run, 15):
            return
        last_min = (time.time() - t1) / 60
        n_done += 1
        tr = json.load(open(os.path.join(D, "train.json")))
        log(a.run, "update %d END (%.0f min): think %.1f, answer %.1f, score %.1f, train %.1f min (onload %.0f s, "
                   "offload %.0f s), wake %s s, sleep %s s | graphs %s, sleep/wake %s | grad norm %.3f, IS weight %.3f | "
                   "mean R %.3f | mixed %.3f | unparseable %.3f | think closed %.3f | tokens %d" % (
                       u, last_min, times.get("think_s", 0) / 60, times.get("answer_s", 0) / 60,
                       times.get("score_s", 0) / 60, tr["t_train"] / 60, tr.get("t_onload", 0), tr.get("t_offload", 0),
                       times.get("wake_s"), times.get("sleep_s"), "on" if mode["graphs"] else "off",
                       "on" if mode["sleep"] else "off (engine per update)", tr.get("grad_norm") or 0,
                       tr.get("is_weight_mean") or 0, s["mean_R_by_sample"], s["mixed_group_share"],
                       s["unparseable_share"], s["think_closed_share"], s["completion_tokens"])
            + " | trainer peak %s GiB" % tr.get("peak_mem_gib")
            + (" | KL to kshot2 (k3) %.5f, mean log-ratio %.5f, step KL (k3) %.6f on %d tokens of %d samples (%.0f s)" % (
                tr["kl_ref_k3"], tr["kl_ref_mean_logratio"], tr["kl_step_k3"], tr["kl_tokens"], tr["kl_samples"],
                tr.get("t_kl", 0)) if "kl_ref_k3" in tr else (" | KL not logged (%s)" % tr["kl_error"] if "kl_error" in tr
                                                               else "")))
        u += 1


def subprocess_rollout(a, D, prev, u, mode):
    """The fallback: one engine subprocess for this update's rollouts (killed if it outlives its output)."""
    cmd = [sys.executable, os.path.join(HERE, "kshot3_rollout.py"), "--prompts", os.path.join(D, "prompts.jsonl"),
           "--model", a.model, "--adapter", prev, "--out", os.path.join(D, "rollouts.jsonl"), "--seed", str(u),
           "--budget", str(a.budget), "--answer-tokens", str(a.answer_tokens), "--max-num-seqs", "256",
           "--tp", str(a.tp), "--no-tp-fusion", "--gpu-memory-utilization", str(GMU)] + ([] if mode["graphs"] else ["--eager"])
    logf = open(os.path.join(D, "rollout.log"), "w")
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    done_at = None
    while p.poll() is None:
        time.sleep(10)
        txt = open(os.path.join(D, "rollout.log"), errors="replace").read()
        if "KSHOT3_ROLLOUT_DONE" in txt and done_at is None:
            done_at = time.time()
        if done_at and time.time() - done_at > 60:
            os.killpg(p.pid, signal.SIGKILL)
            break
    txt = open(os.path.join(D, "rollout.log"), errors="replace").read()
    if "KSHOT3_ROLLOUT_DONE" not in txt:
        raise RuntimeError("engine subprocess failed: %s" % txt[-300:])
    line = [l for l in txt.splitlines() if l.startswith("KSHOT3_ROLLOUT_DONE")][0]
    times = json.loads(line.split(" ", 1)[1])
    roll = [l for l in txt.splitlines() if l.startswith("ROLLOUT")][0]
    import ast
    C = ast.literal_eval(roll.split("|")[1].strip())
    n_tok = int(roll.split("completion tokens")[1].split("|")[0])
    time.sleep(15)                                               # the killed workers' GPU memory to come back
    return C, n_tok, times


# ------------------------------------------------------------------ train

class Offloader:
    """Base weights, LoRA, buffers and the AdamW state of a policy to persistent pinned CPU buffers and back."""

    # job 178760: the trainer ran out of memory at ~71 GB next to the sleeping engine (3.6 GB) and its own context/NCCL
    # (~4 GB). The KL reference adapter ("r") and the AdamW state ("o") therefore stay on CPU except when used: the
    # reference only for the KL forwards, the AdamW state only for the optimizer step (after the activations are gone).

    def __init__(self, model, opt, device):
        self.model, self.opt, self.device, self.bufs = model, opt, device, {}

    def _tensors(self, kinds="prbo"):
        seen = set()
        for n, p in self.model.named_parameters(remove_duplicate=True):
            if id(p) not in seen:
                seen.add(id(p))
                kind = "r" if ".ref." in n else "p"
                if kind in kinds:
                    yield (kind, id(p)), p, None
        if "b" in kinds:
            for m in self.model.modules():
                for k, b in m._buffers.items():
                    if b is not None and id(b) not in seen:
                        seen.add(id(b))
                        yield ("b", id(m), k), b, (m, k)
        if "o" in kinds:
            for p, st in self.opt.state.items():
                for k, v in st.items():
                    if hasattr(v, "is_cuda") and id(v) not in seen:
                        seen.add(id(v))
                        yield ("o", id(p), k), v, (st, k)

    def offload(self, kinds="prbo"):
        import torch
        items = list(self._tensors(kinds))
        for key, t, _ in items:
            if t.device.type == "cpu":
                continue
            buf = self.bufs.get(key)
            if buf is None:
                buf = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                self.bufs[key] = buf
            buf.copy_(t.data if hasattr(t, "data") else t, non_blocking=True)
        torch.cuda.synchronize(self.device)
        for key, t, where in items:
            if key in self.bufs and t.device.type != "cpu":
                self._set(t, where, self.bufs[key])
        if "p" in kinds:
            for p in self.model.parameters():
                p.grad = None
        torch.cuda.empty_cache()

    def onload(self, kinds="pb"):
        import torch
        for key, t, where in list(self._tensors(kinds)):
            if t.device.type == "cpu" and key in self.bufs:
                self._set(t, where, self.bufs[key].to(self.device, non_blocking=True))
        torch.cuda.synchronize(self.device)

    @staticmethod
    def _set(t, where, new):
        if where is None:                        # a parameter: keep the object, swap its storage
            t.data = new
        elif isinstance(where[0], dict):         # an optimiser state tensor
            where[0][where[1]] = new
        else:                                    # a module buffer
            where[0]._buffers[where[1]] = new


class KLProbe:
    """KL logging on a fixed subsample (owner 12-01; never stops or changes training): 4 of this rank's trained samples
    (seeded by update and rank), completion tokens of mask 1, temperature 1.
      kl_ref_k3              KL(pi_cur || pi_kshot2), k3: mean of r - 1 - log r, r = pi_ref / pi_cur (pi_cur = the
                             adapter the samples were drawn from, before this update's step)
      kl_ref_mean_logratio   mean of log pi_cur - log pi_ref
      kl_step_k3             KL(pi_old || pi_new), k3 with r = pi_new / pi_old (after the optimizer step)
    Every local step is in try/except; the all-reduce runs on every rank whatever happened (a failed rank adds a flag)."""

    def __init__(self, policy, samples, dist, rank, u, run):
        import random
        from llm_finetune.rl_dataxp import trainer as TR
        self.p, self.dist, self.rank, self.u, self.run = policy, dist, rank, u, run
        self.cur, self.err, self.sub = [], None, []
        try:
            mine = TR.shard_samples(samples, dist.world, dist.rank)
            self.sub = random.Random("kshot3-kl|%d|%d" % (u, rank)).sample(mine, min(4, len(mine)))
        except Exception as e:                   # noqa: BLE001
            self.err = "subsample: %s" % str(e)[:200]
        self.sums = [0.0, 0.0, 0.0, 0.0]          # ref k3, ref logratio, step k3, tokens

    def _lp(self, s, ref=False):
        import torch
        with torch.no_grad():
            if ref:
                lp = self.p.ref_logprobs(s["prompt_ids"], s["completion_ids"], 1.0)
            else:
                lp, _ = self.p.logprobs(s["prompt_ids"], s["completion_ids"], 1.0)
        m = torch.tensor(s["mask"], device=lp.device, dtype=torch.float32) > 0
        return lp.float()[m]

    def before(self):
        if self.err:
            return
        try:
            for s in self.sub:
                cur, ref = self._lp(s), self._lp(s, ref=True)
                d = ref - cur
                self.sums[0] += float((torch_exp(d) - 1 - d).sum())
                self.sums[1] += float((-d).sum())
                self.sums[3] += float(cur.numel())
                self.cur.append(cur)
        except Exception as e:                   # noqa: BLE001
            self.err = "before: %s" % str(e)[:200]
        finally:
            self._restore()

    def after(self):
        if self.err:
            return
        try:
            for s, cur in zip(self.sub, self.cur):
                d = self._lp(s) - cur
                self.sums[2] += float((torch_exp(d) - 1 - d).sum())
        except Exception as e:                   # noqa: BLE001
            self.err = "after: %s" % str(e)[:200]

    def _restore(self):
        try:
            self.p.model.set_adapter("default")
            self.p._restore_grad_flags()
        except Exception:                        # noqa: BLE001
            pass

    def result(self):
        import torch
        v = torch.tensor(self.sums + [1.0 if self.err else 0.0], dtype=torch.float64, device=self.p.device)
        try:
            self.dist.all_reduce_(v)
        except Exception as e:                   # noqa: BLE001
            return {"kl_error": "all-reduce: %s" % str(e)[:200]}
        if self.err and self.rank == 0:
            log(self.run, "coloc train: KL logging error at update %d (%s); training continues" % (self.u, self.err))
        if float(v[4]) > 0 or float(v[3]) <= 0:
            return {"kl_error": self.err or "a rank failed", "kl_tokens": int(v[3])}
        n = float(v[3])
        return {"kl_ref_k3": float(v[0]) / n, "kl_ref_mean_logratio": float(v[1]) / n, "kl_step_k3": float(v[2]) / n,
                "kl_tokens": int(n), "kl_samples": 4 * self.dist.world}


def torch_exp(x):
    import torch
    return torch.exp(x)


def train(a):
    import torch
    from llm_finetune.rl_dataxp import trainer as TR
    from llm_finetune.rl_dataxp.turn_grpo import train_masked
    cfg = TR.load_config(a.config, [])
    cfg["run_dir"] = a.run
    cfg["model"]["path"] = a.model
    cfg.setdefault("rollout", {})["temperature"] = 1.0
    g = cfg["grpo"]
    g.update(iterations=1, kl_coef=0.0, kl_reference="base")
    g.update(layer_segment=2048, seq_chunk=2048)       # memory only (job 178760's OOM); the math is unchanged
    rank = int(os.environ.get("RANK", "0"))
    if not wait_for(os.path.join(a.ctl, "ENGINE_ASLEEP"), a.run):
        return
    u = first_open(a.run)
    prev_dir = ud(a.run, u - 1)
    have_prev = u > 1 and os.path.exists(os.path.join(prev_dir, "adapter", "adapter_model.safetensors"))
    cfg["policy"]["init_adapter"] = os.path.join(prev_dir, "adapter") if have_prev else a.adapter_in
    t0 = time.time()
    dist = TR.Dist(int(cfg["dist"]["timeout_min"]))
    policy = TR.Policy(cfg, dist.device)
    dist.broadcast_params(policy.params)
    opt = torch.optim.AdamW(policy.params, lr=float(g["lr"]), betas=tuple(float(b) for b in g["betas"]),
                            eps=float(g["eps"]), weight_decay=float(g["weight_decay"]))
    opt_in = os.path.join(prev_dir, "optimizer.pt") if have_prev and os.path.exists(
        os.path.join(prev_dir, "optimizer.pt")) else a.opt_in
    if opt_in:
        opt.load_state_dict(torch.load(opt_in, map_location=policy.device, weights_only=False))
        for pg in opt.param_groups:
            pg["lr"] = float(g["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: 1.0)
    kl_ok = False
    if a.kl_ref is None:                         # default: the run's start point (kshot2), as relayed to Orchard
        dflt = os.path.join(a.run, "xfer", "static", "kshot2_final")
        a.kl_ref = dflt if os.path.exists(os.path.join(dflt, "adapter_model.safetensors")) else ""
    if a.kl_ref:                                 # KL logging (owner 12-01): the kshot2 adapter as a frozen second adapter
        try:
            policy.model.load_adapter(a.kl_ref, adapter_name="ref", is_trainable=False, torch_device="cpu")
            policy.model.set_adapter("default")
            policy._restore_grad_flags()
            policy.ref_mode = "init"
            kl_ok = True
        except Exception as e:                   # noqa: BLE001
            log(a.run, "coloc train: rank %d: KL reference adapter not loaded (%s)" % (rank, str(e)[:200]))
        # PEFT's load_adapter(is_trainable=False) puts the whole model in eval mode, which turns the decoder layers'
        # gradient checkpointing off (GradientCheckpointingLayer checkpoints only in training mode): jobs 178760 and
        # 178808 ran out of memory on the first 14k-24k-token sample with every layer's activations kept. Back to
        # training mode, dropout still 0 (Policy's rule: deterministic log-probs).
        policy.model.train()
        for mod in policy.model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.0
        flag = torch.tensor([1.0 if kl_ok else 0.0], dtype=torch.float64, device=policy.device)
        dist.all_reduce_(flag)                   # KL on only when every rank has the reference (same collectives)
        kl_ok = int(round(float(flag[0]))) == dist.world
        if rank == 0:
            log(a.run, "coloc train: KL logging %s (reference %s)" % ("on" if kl_ok else "off", a.kl_ref))
    off = Offloader(policy.model, opt, policy.device)
    off.offload()
    orig_step = opt.step

    def step_with_state(*args, **kw):                  # the AdamW state comes to the GPU only for the step
        off.onload("o")
        return orig_step(*args, **kw)
    opt.step = step_with_state
    free, total = torch.cuda.mem_get_info(policy.device)
    log(a.run, "coloc train: rank %d GPU memory after offload: %.1f GB used by all processes, %.1f GB reserved by "
               "this one" % (rank, (total - free) / 2 ** 30, torch.cuda.memory_reserved(policy.device) / 2 ** 30))
    dist.barrier()
    if rank == 0:
        log(a.run, "coloc train: %d ranks, adapter %s, optimizer %s, from update %d; loaded and offloaded in %.0f s" % (
            dist.world, cfg["policy"]["init_adapter"], opt_in, u, time.time() - t0))
        open(os.path.join(a.ctl, "TRAINER_READY"), "w").close()
    while True:
        D = ud(a.run, u)
        while not os.path.exists(os.path.join(D, "samples.done")):
            if stopped():
                dist.barrier()
                dist.close()
                return
            time.sleep(10)
        t1 = time.time()
        off.onload("pb")                         # base, LoRA, buffers; not the KL reference, not the AdamW state
        t_on = time.time() - t1
        samples = [json.loads(l) for l in open(os.path.join(D, "samples.jsonl"), encoding="utf-8") if l.strip()]
        c0 = policy.checksum()
        tk = time.time()
        kl = KLProbe(policy, samples, dist, rank, u, a.run) if kl_ok else None
        if kl:
            try:
                off.onload("r")
                kl.before()                      # log-probs under the sampling adapter and under kshot2's
            finally:
                off.offload("r")
        t_kl = time.time() - tk
        t2 = time.time()
        policy.model.train()                     # checkpointing on (see the KL reference load above)
        m = train_masked(policy, samples, dist, cfg, opt, sched)
        m.update(samples=len(samples), t_train=round(time.time() - t2, 1), t_onload=round(t_on, 1),
                 checksum_before=c0, checksum_after=policy.checksum(), ranks=dist.world)
        if kl:
            tk = time.time()
            kl.after()                           # log-probs under the updated adapter
            m.update(kl.result())                # collective: every rank calls it
            m["t_kl"] = round(t_kl + time.time() - tk, 1)
        if rank == 0:
            policy.save_adapter(os.path.join(D, "adapter.tmp"))
            torch.save(opt.state_dict(), os.path.join(D, "optimizer.pt.tmp"))
        dist.barrier()
        t3 = time.time()
        off.offload()
        m["t_offload"] = round(time.time() - t3, 1)
        dist.barrier()
        if rank == 0:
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
    ap.add_argument("--ctl", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pool")
    ap.add_argument("--config")
    ap.add_argument("--adapter-in", required=True)
    ap.add_argument("--opt-in", default=None)
    ap.add_argument("--kl-ref", default=None, help="adapter for the KL-to-start log (kshot2's); none: no KL logging")
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--budget", type=int, default=8000)
    ap.add_argument("--answer-tokens", type=int, default=1024)
    ap.add_argument("--max-updates", type=int, default=0)
    ap.add_argument("--prompts-per-update", type=int, default=0)
    a = ap.parse_args()
    CTL["dir"] = a.ctl
    os.makedirs(a.ctl, exist_ok=True)
    if a.mode == "gen":
        gen(a)
        sys.stdout.flush()
        os._exit(0)                                  # an engine's shutdown can hang holding the GPUs
    train(a)


if __name__ == "__main__":
    main()
