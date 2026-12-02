"""kshot5-reader (coordinator's build order 12-02), colocated on one Orchard 4-GPU node with kshot3_coloc's runner: one
vLLM engine (TP 4, CUDA graphs on, the three O2 TP fusion passes off, sleep mode) and 4 trainer ranks take turns on the
same GPUs; the trainer offloads to pinned CPU memory between updates; the keep-node launcher restarts a failed launch.
Method:
  policy   LoRA r64 from kshot2 final; only its thinking tokens are trained.
  reader   a frozen copy of kshot2 final, the engine's second adapter. The engine serves exactly two adapters, policy
           and reader (max_loras 2); each update loads both under fresh LoRA ids after the wake (nothing cached across a
           sleep).
  gen      update U: the 64 prompts of update U (pool.jsonl.gz 'update'); 4 thoughts per prompt from the policy (T 1,
           top_p 1, top_k off, <= 8000 tokens, stop at '</think>' or '<|im_end|>', the sampler's log-prob of each token
           kept); the think closed by token ids (budget / '<|im_end|>' end: '\\n</think>\\n\\n'; a sampled '</think>':
           '\\n\\n'); then the reader's greedy answer (T 0, <= 1024 tokens, the top-20 log-probs of every answer token).
  reward   per thought R = sum_k w_k p_k / sum_k w_k over the question's weight-1 lines (the pool's 'truth', 'weight':
           1 moving, .25 'same'); p_k = the reader's probability of the simulator-true word renormalised over ' up' /
           ' down' / ' same', read at line k's direction token in the reader's own answer (facets.pred_facets' word for k,
           located as the last '<k>: <word>' of its CHANGES block, kshot3_score.locate); a line the reader does not
           answer, cannot be located, or whose word token is not one of the three counts 0.
  train    RLOO over a prompt's 4 thoughts on the reward alone: A_i = R_i - mean_{j != i} R_j. Loss, per trained token
           t of thought i: -A_i c_t log pi(t) + 0.005 k3_t, k3_t = exp(d_t) - d_t - 1, d_t = log pi_kshot2(t) - log pi(t)
           (both the trainer's: the frozen kshot2 adapter's log-probs from a no-grad pass, cached; turn_grpo.py:330-332's
           form; coordinator 12-02 12:30), summed over the update and divided by 64 * 4 * 8000; c_t = the validated
           runner's truncated importance weight min(pi_train(t) / pi_sampler(t), 2), detached (one optimizer step per
           update: the PPO ratio is identically 1). Trained tokens: the thought's sampled tokens (a sampled '</think>'
           included); forced-close and answer tokens carry no loss. AdamW lr 2e-5 constant, betas (.9, .99), clip 1.
Run: until the pool is exhausted or the time budget (HOURS since RUN/t_start; an update is not begun when the last one's
duration would end past it): both are final stops ('stop rule: ...', 'time: ...'). Every update's adapter is kept
(upd_U/adapter); the previous update's optimizer.pt is removed once the next is saved.

    python kshot5_coloc.py gen --rundir RUN --ctl CTL --model M --pool POOL --adapter-in A --reader R [--tp 4] [--hours H]
    torchrun --nproc_per_node 4 kshot5_coloc.py train --rundir RUN --ctl CTL --model M --config CFG --adapter-in A --reader R
    python kshot5_coloc.py rollout ...   (the fallback after a sleep / wake error: one engine subprocess per update)
"""
import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
os.environ.setdefault("CON1_LIB", HERE)
import kshot3_coloc as K3  # noqa: E402
from kshot3_coloc import Offloader, first_open, log, release, ud, wait_for  # noqa: E402

GMU = 0.85
N_THOUGHTS, BUDGET, ANSWER_TOKENS, TOPK = 4, 8000, 1024, 20
BETA = 0.005                # k3 KL to kshot2 per thinking token, in the loss (coordinator 12-02 12:30)
CONST = 64 * N_THOUGHTS * BUDGET
IS_CAP = 2.0
WORDS = ("up", "down", "same")
READER_ID0 = 100000


def stop(run, why, final=True):
    K3.stop(run, why, final)


def stopped():
    return K3.stopped()


# ------------------------------------------------------------------ pool

def pool_rows(pool):
    with gzip.open(pool, "rt", encoding="utf-8") as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def pool_updates(pool):
    return max((r["update"] for r in pool_rows(pool)), default=0)


def pool_stop(run, u, pool):
    n = pool_updates(pool)
    if u <= n:
        return False
    stop(run, "stop rule: pool exhausted after update %d (the pool fills %d updates)" % (u - 1, n))
    return True


def select(pool, u, out):
    P = [r for r in pool_rows(pool) if r["update"] == u]
    with open(out, "w", encoding="utf-8") as fo:
        for r in P:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    return P


# ------------------------------------------------------------------ rollouts and reward

def make_engine(model, tp, eager, sleep=True):
    from vllm import LLM
    from kshot3_rollout import TP_PASSES_OFF
    return LLM(model=model, dtype="bfloat16", max_model_len=32768, gpu_memory_utilization=GMU, max_num_seqs=256,
               enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0}, enable_lora=True,
               max_lora_rank=64, max_loras=2, tensor_parallel_size=tp, enforce_eager=eager, enable_sleep_mode=sleep,
               compilation_config=TP_PASSES_OFF)


def loras(u, policy_dir, reader_dir):
    from vllm.lora.request import LoRARequest
    return LoRARequest("policy_u%d" % u, u, policy_dir), LoRARequest("reader_u%d" % u, READER_ID0 + u, reader_dir)


def read_lines(tok, q, aids, lps, cands, F, offsets, locate, C):
    """{metric: (p of the true word, the reader's greedy word or None, why)} for the question's weight-1 lines."""
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    body = aids[:-1] if aids and aids[-1] == im_end else aids
    offs, text = offsets(tok, body)
    pf = F.pred_facets(text, "dir", q)
    d = dict(pf.get("dir") or {}) if pf["regime"].startswith("applied") else {}
    C["reader regime " + pf["regime"]] += 1
    out = {}
    for k, td in q["truth"].items():
        if k not in d:
            out[k] = (0.0, None, "unanswered")
            continue
        span = locate(text, k, d[k])
        if span is None:
            out[k] = (0.0, d[k], "not located")
            continue
        hit = [i for i in range(len(body)) if offs[i] < span[1] and span[0] < offs[i + 1]]
        if not hit or body[hit[0]] not in cands.values():
            out[k] = (0.0, d[k], "word token not ' up' / ' down' / ' same'")
            continue
        lpd = lps[hit[0]] or {}
        pr = {w: (math.exp(lpd[c].logprob) if c in lpd else 0.0) for w, c in cands.items()}
        z = sum(pr.values())
        out[k] = (pr[td] / z if z > 0 else 0.0, d[k], "read")
    for k, (p, w, why) in out.items():
        C["lines " + why] += 1
    return out, text


def rollout5(llm, pol, rdr, tok, P, u, out_path, t0=None):
    """4 thoughts per prompt (policy), the reader's greedy answer after each, the reward; writes out_path (one line per
    thought) and returns (counters, stats, times)."""
    from vllm import SamplingParams
    import facets as F
    from kshot3_rollout import lp_of, render_prompts
    from kshot3_score import locate, offsets
    t0 = t0 or time.time()
    THINK_END = tok.convert_tokens_to_ids("</think>")
    IM_END = tok.convert_tokens_to_ids("<|im_end|>")
    CLOSE = tok.encode("\n</think>\n\n", add_special_tokens=False)
    NL2 = tok.encode("\n\n", add_special_tokens=False)
    cands = {}
    for w in WORDS:
        c = tok.encode(" " + w, add_special_tokens=False)
        if len(c) != 1:
            raise SystemExit("' %s' is not one token: %s" % (w, c))
        cands[w] = c[0]
    ids_all = render_prompts(tok, P)

    def seed(*parts):
        return int(hashlib.sha1("|".join(str(x) for x in parts).encode()).hexdigest()[:8], 16)

    times, C = {}, collections.Counter()
    t1 = time.time()
    reqs = [(p, ids, j) for p, ids in zip(P, ids_all) for j in range(N_THOUGHTS)]
    sp1 = [SamplingParams(n=1, temperature=1.0, top_p=1.0, top_k=0, max_tokens=BUDGET, logprobs=0,
                          stop_token_ids=[THINK_END, IM_END], seed=seed("kshot5-think", u, p["sid"], j),
                          skip_special_tokens=False) for p, ids, j in reqs]
    outs1 = llm.generate([{"prompt_token_ids": ids} for p, ids, j in reqs], sp1, lora_request=pol)
    times["think_s"] = round(time.time() - t1, 1)
    cont, meta = [], []
    for (p, ids, j), o in zip(reqs, outs1):
        g = o.outputs[0]
        tids, tlp = list(g.token_ids), lp_of(g.logprobs, list(g.token_ids))
        if g.finish_reason == "length":
            end = "budget"
        elif g.stop_reason == THINK_END or (tids and tids[-1] == THINK_END):
            end = "closed"
            if not tids or tids[-1] != THINK_END:
                raise RuntimeError("closed by '</think>' but the id is not in vLLM's output (%s)" % p["sid"])
        else:
            end = "im_end"
            if tids and tids[-1] == IM_END:
                tids, tlp = tids[:-1], tlp[:-1]
        C["think " + end] += 1
        close = list(NL2) if end == "closed" else list(CLOSE)
        cont.append(ids + tids + close)
        meta.append((p, j, ids, tids, tlp, end, close))
    t2 = time.time()
    sp2 = SamplingParams(n=1, temperature=0.0, max_tokens=ANSWER_TOKENS, logprobs=TOPK, stop_token_ids=[IM_END],
                         skip_special_tokens=False)
    outs2 = llm.generate([{"prompt_token_ids": c} for c in cont], [sp2] * len(cont), lora_request=rdr)
    times["answer_s"] = round(time.time() - t2, 1)
    t3 = time.time()
    R_all, by_kind, by_fam = [], collections.defaultdict(list), collections.defaultdict(list)
    acc = collections.Counter()
    groups = collections.defaultdict(list)
    n_tok = 0
    with open(out_path, "w", encoding="utf-8") as fo:
        for (p, j, ids, tids, tlp, end, close), o in zip(meta, outs2):
            g = o.outputs[0]
            aids = list(g.token_ids)
            reads, text = read_lines(tok, p, aids, g.logprobs, cands, F, offsets, locate, C)
            wsum = sum(p["weight"][k] for k in p["truth"])
            R = sum(p["weight"][k] * reads[k][0] for k in p["truth"]) / wsum
            for k, td in p["truth"].items():
                mv = "moving" if td in ("up", "down") else "same"
                acc[mv + " lines"] += 1
                acc[mv + " right"] += reads[k][1] == td
                acc[mv + " p"] += reads[k][0]
            R_all.append(R)
            by_kind[p["kind"]].append(R)
            by_fam[p["variant"]].append(R)
            groups[p["sid"]].append(R)
            n_tok += len(tids) + len(close) + len(aids)
            C["answer " + str(g.finish_reason)] += 1
            fo.write(json.dumps({"key": "%s|%d" % (p["sid"], j), "group": p["sid"], "sample": j, "variant": p["variant"],
                                 "kind": p["kind"], "prompt_ids": ids, "completion_ids": tids, "lp_behav": tlp,
                                 "think_end": end, "close_ids": close, "answer_ids": aids, "answer_text": text,
                                 "R": R, "lines": {k: [round(v[0], 6), v[1], v[2]] for k, v in reads.items()}},
                                ensure_ascii=False) + "\n")
    times["reward_s"] = round(time.time() - t3, 1)
    n = max(1, len(R_all))
    spread = [max(v) - min(v) for v in groups.values()]
    st = {"thoughts": len(R_all), "prompts": len(groups), "mean_R": sum(R_all) / n,
          "mean_R_by_kind": {k: sum(v) / len(v) for k, v in sorted(by_kind.items())},
          "mean_R_by_family": {k: sum(v) / len(v) for k, v in sorted(by_fam.items())},
          "moving_line_acc": acc["moving right"] / max(1, acc["moving lines"]),
          "moving_line_p": acc["moving p"] / max(1, acc["moving lines"]),
          "same_line_acc": acc["same right"] / max(1, acc["same lines"]),
          "group_R_spread_mean": sum(spread) / max(1, len(spread)),
          "groups_with_spread": sum(1 for s in spread if s > 1e-6) / max(1, len(spread)),
          "think_budget_share": C["think budget"] / n, "think_closed_share": C["think closed"] / n,
          "unanswered_line_share": C["lines unanswered"] / max(1, sum(v for k, v in C.items() if k.startswith("lines "))),
          "completion_tokens": n_tok, "counts": dict(C)}
    return C, st, times


def gen(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    os.makedirs(a.ctl, exist_ok=True)
    if pool_stop(a.run, first_open(a.run), a.pool):             # before an engine is started
        return
    t0 = time.time()
    mode = {"graphs": True, "sleep": True}
    try:
        llm = make_engine(a.model, a.tp, False)
    except Exception as e:                                       # noqa: BLE001
        log(a.run, "coloc gen: graph engine failed (%s): starting eager" % str(e)[:200])
        import gc
        gc.collect()
        mode["graphs"] = False
        llm = make_engine(a.model, a.tp, True)
    log(a.run, "coloc gen: engine ready %.0f s (TP %d, graphs %s, sleep mode on, max_loras 2: policy + reader)" % (
        time.time() - t0, a.tp, "on" if mode["graphs"] else "off"))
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
    u, last_min = u0, 0.0
    while not stopped():
        prev = os.path.join(ud(a.run, u - 1), "adapter") if u > 1 else a.adapter_in
        el = time.time() - t_start
        if el + last_min * 60 > a.hours * 3600:
            stop(a.run, "time: %.0f min elapsed, the last update took %.0f min" % (el / 60, last_min))
            return
        D = ud(a.run, u)
        os.makedirs(D, exist_ok=True)
        t1 = time.time()
        if os.path.exists(os.path.join(D, "samples.done")) and os.path.exists(os.path.join(D, "stats.json")):
            log(a.run, "update %d: rollouts from the previous launch reused (adapter %s)" % (u, prev))
            if not wait_for(os.path.join(D, "DONE"), a.run, 15):
                return
            last_min = (time.time() - t1) / 60
            u += 1
            continue
        if pool_stop(a.run, u, a.pool):
            return
        P = select(a.pool, u, os.path.join(D, "prompts.jsonl"))
        log(a.run, "update %d START (policy %s; %d prompts: %s)" % (
            u, prev, len(P), dict(collections.Counter(r["kind"] for r in P))))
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
            pol, rdr = loras(u, prev, a.reader)
            C, s, tt = rollout5(llm, pol, rdr, tok, P, u, os.path.join(D, "samples.jsonl"), t1)
            times.update(tt)
            json.dump(s, open(os.path.join(D, "stats.json"), "w"), indent=1)
        else:
            sub = subprocess_rollout(a, D, prev, u, mode)
            times.update(sub)
            s = json.load(open(os.path.join(D, "stats.json")))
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
        tr = json.load(open(os.path.join(D, "train.json")))
        log(a.run, "update %d END (%.0f min): think %.1f, answer %.1f, reward %.1f, train %.1f min (ref %.1f) | "
                   "mean R %.3f (pair %.3f, copy-wrong %.3f) | moving lines: reader right %.3f, p %.3f | groups with "
                   "spread %.3f, mean spread %.3f | think budget %.3f, closed %.3f | KL to kshot2 (k3) %.5f / token, "
                   "log-ratio %.5f / token | mean |A| %.4f | grad norm %.4f, IS weight %.3f | peak %s GiB | graphs %s, "
                   "sleep/wake %s" % (
                       u, last_min, times.get("think_s", 0) / 60, times.get("answer_s", 0) / 60,
                       times.get("reward_s", 0) / 60, tr["t_train"] / 60, tr.get("t_ref", 0) / 60, s["mean_R"],
                       s["mean_R_by_kind"].get("pair", float("nan")), s["mean_R_by_kind"].get("cw", float("nan")),
                       s["moving_line_acc"], s["moving_line_p"], s["groups_with_spread"], s["group_R_spread_mean"],
                       s["think_budget_share"], s["think_closed_share"], tr.get("kl_k3_tok", float("nan")),
                       tr.get("logratio_tok", float("nan")),
                       tr.get("abs_adv_mean", float("nan")), tr.get("grad_norm") or 0, tr.get("is_weight_mean") or 0,
                       tr.get("peak_mem_gib"), "on" if mode["graphs"] else "off",
                       "on" if mode["sleep"] else "off (engine per update)"))
        u += 1


def subprocess_rollout(a, D, prev, u, mode):
    cmd = [sys.executable, os.path.join(HERE, "kshot5_coloc.py"), "rollout", "--rundir", a.run, "--ctl", a.ctl,
           "--model", a.model, "--adapter-in", prev, "--reader", a.reader, "--update", str(u), "--tp", str(a.tp)] + \
        ([] if mode["graphs"] else ["--eager"])
    logf = open(os.path.join(D, "rollout.log"), "w")
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    done_at = None
    while p.poll() is None:
        time.sleep(10)
        txt = open(os.path.join(D, "rollout.log"), errors="replace").read()
        if "KSHOT5_ROLLOUT_DONE" in txt and done_at is None:
            done_at = time.time()
        if done_at and time.time() - done_at > 60:
            os.killpg(p.pid, signal.SIGKILL)
            break
    txt = open(os.path.join(D, "rollout.log"), errors="replace").read()
    if "KSHOT5_ROLLOUT_DONE" not in txt:
        raise RuntimeError("engine subprocess failed: %s" % txt[-300:])
    time.sleep(15)
    return json.loads([l for l in txt.splitlines() if l.startswith("KSHOT5_ROLLOUT_DONE")][0].split(" ", 1)[1])


def rollout_main(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    D = ud(a.run, a.update)
    P = [json.loads(l) for l in open(os.path.join(D, "prompts.jsonl"), encoding="utf-8") if l.strip()]
    llm = make_engine(a.model, a.tp, a.eager, sleep=False)
    pol, rdr = loras(a.update, a.adapter_in, a.reader)
    C, s, times = rollout5(llm, pol, rdr, tok, P, a.update, os.path.join(D, "samples.jsonl"))
    json.dump(s, open(os.path.join(D, "stats.json"), "w"), indent=1)
    print("KSHOT5_ROLLOUT_DONE %s" % json.dumps(times), flush=True)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ train

def train(a):
    import torch
    from llm_finetune.rl_dataxp import trainer as TR
    cfg = TR.load_config(a.config, [])
    cfg["run_dir"] = a.run
    cfg["model"]["path"] = a.model
    cfg.setdefault("rollout", {})["temperature"] = 1.0
    g = cfg["grpo"]
    g.update(iterations=1, kl_coef=0.0, kl_reference="base", layer_segment=2048, seq_chunk=2048)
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
        os.path.join(prev_dir, "optimizer.pt")) else None
    if opt_in:
        opt.load_state_dict(torch.load(opt_in, map_location=policy.device, weights_only=False))
        for pg in opt.param_groups:
            pg["lr"] = float(g["lr"])
    # the frozen kshot2 adapter: the KL reference (the reader's copy lives in the engine)
    policy.model.load_adapter(a.reader, adapter_name="ref", is_trainable=False, torch_device="cpu")
    policy.model.set_adapter("default")
    policy._restore_grad_flags()
    policy.ref_mode = "init"
    policy.model.train()                         # load_adapter(is_trainable=False) set eval: checkpointing back on
    for mod in policy.model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    off = Offloader(policy.model, opt, policy.device)
    off.offload()
    orig_step = opt.step

    def step_with_state(*args, **kw):
        off.onload("o")
        return orig_step(*args, **kw)
    opt.step = step_with_state
    dist.barrier()
    if rank == 0:
        log(a.run, "coloc train: %d ranks, adapter %s, optimizer %s, KL reference %s, from update %d; loaded and "
                   "offloaded in %.0f s" % (dist.world, cfg["policy"]["init_adapter"], opt_in, a.reader, u,
                                           time.time() - t0))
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
        off.onload("pb")
        t_on = time.time() - t1
        S = [json.loads(l) for l in open(os.path.join(D, "samples.jsonl"), encoding="utf-8") if l.strip()]
        G = collections.defaultdict(list)
        for s in S:
            G[s["group"]].append(s)
        mine = [G[k] for k in sorted(G)][rank::dist.world]          # whole groups per rank: RLOO is within a group
        # 1. the frozen kshot2 adapter's log-probs of each thought's trained tokens (no grad), cached for the KL term
        tr = time.time()
        off.onload("r")
        try:
            for grp in mine:
                for s in grp:
                    if s["completion_ids"]:
                        s["lp_ref"] = policy.ref_logprobs(s["prompt_ids"], s["completion_ids"], 1.0).float()
        finally:
            off.offload("r")
        t_ref = time.time() - tr
        # 2. RLOO advantages within each group, on the reward alone
        for grp in mine:
            r = [s["R"] for s in grp]
            n = len(r)
            for s, ri in zip(grp, r):
                s["A"] = ri - (sum(r) - ri) / (n - 1) if n > 1 else 0.0
        # 3. one gradient step on the thinking tokens: per token -A c_t log pi + BETA k3, k3 = exp(d) - d - 1,
        #    d = log pi_kshot2 - log pi (both the trainer's; turn_grpo.py:330-332's form), summed / CONST
        t2 = time.time()
        policy.model.train()
        c0 = policy.checksum()
        st = torch.zeros(8, dtype=torch.float64, device=policy.device)   # tokens, sum w, capped, samples, k3, |A|, log-ratio
        torch.cuda.reset_peak_memory_stats(policy.device)
        for grp in mine:
            for s in grp:
                if not s["completion_ids"]:
                    continue
                lp, _ = policy.logprobs(s["prompt_ids"], s["completion_ids"], 1.0)
                lp = lp.float()
                lb = torch.tensor(s["lp_behav"], device=lp.device, dtype=torch.float32)
                with torch.no_grad():
                    w = torch.clamp(torch.exp(lp.detach() - lb), max=IS_CAP)
                    st[0] += lp.numel()
                    st[1] += float(w.sum())
                    st[2] += float((torch.exp(lp.detach() - lb) > IS_CAP).sum())
                d = s["lp_ref"] - lp
                k3 = torch.exp(d) - d - 1
                ((-s["A"] * w * lp + BETA * k3).sum() / CONST).backward()
                with torch.no_grad():
                    st[3] += 1
                    st[4] += float(k3.detach().sum())
                    st[5] += abs(s["A"])
                    st[6] += float((-d.detach()).sum())
                del s["lp_ref"]
        dist.all_reduce_grads(policy.params)
        gn = float(torch.nn.utils.clip_grad_norm_(policy.params, float(g["max_grad_norm"])))
        opt.step()
        opt.zero_grad(set_to_none=True)
        dist.all_reduce_(st)
        peak = torch.tensor([torch.cuda.max_memory_allocated(policy.device) / 2 ** 30], dtype=torch.float64,
                            device=policy.device)
        dist.all_reduce_(peak, op="max")
        m = {"tokens": int(st[0]), "is_weight_mean": float(st[1]) / max(1.0, float(st[0])),
             "is_capped_share": float(st[2]) / max(1.0, float(st[0])), "trained_samples": int(st[3]),
             "kl_k3_tok": float(st[4]) / max(1.0, float(st[0])), "logratio_tok": float(st[6]) / max(1.0, float(st[0])),
             "abs_adv_mean": float(st[5]) / max(1.0, float(st[3])),
             "grad_norm": gn, "lr": opt.param_groups[0]["lr"], "peak_mem_gib": round(float(peak[0]), 2),
             "t_train": round(time.time() - t2, 1), "t_ref": round(t_ref, 1), "t_onload": round(t_on, 1),
             "checksum_before": c0, "checksum_after": policy.checksum(), "ranks": dist.world, "samples": len(S),
             "beta": BETA, "loss_divisor": CONST}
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
    ap.add_argument("mode", choices=["gen", "train", "rollout"])
    ap.add_argument("--rundir", dest="run", required=True)   # not --run: torchrun reads it as its --run-path
    ap.add_argument("--ctl", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pool")
    ap.add_argument("--config")
    ap.add_argument("--adapter-in", required=True)
    ap.add_argument("--reader", required=True, help="kshot2 final: the frozen reader and the KL reference")
    ap.add_argument("--hours", type=float, default=23.0)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--update", type=int)
    ap.add_argument("--eager", action="store_true")
    a = ap.parse_args()
    K3.CTL["dir"] = a.ctl
    os.makedirs(a.ctl, exist_ok=True)
    if a.mode == "rollout":
        rollout_main(a)
    if a.mode == "gen":
        gen(a)
        sys.stdout.flush()
        os._exit(0)                                  # an engine's shutdown can hang holding the GPUs
    train(a)


if __name__ == "__main__":
    main()
