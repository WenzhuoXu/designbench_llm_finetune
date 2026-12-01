"""kshot4 SFT with the pair term (coordinator's build order 12-01; torchrun, data-parallel ranks).

    torchrun --nproc_per_node 4 kshot4_train.py --config configs/rl/kshot2_drc.yaml --model M --init-adapter A \\
        --rows pair_rows.jsonl sib_rows.jsonl r_rows.jsonl --run-dir DIR [--rows-per-step 16] [--lr 1e-4] \\
        [--warmup 0.03] [--seed 0] [--save-every 10]

Rows: kshot4 pair rows and SIB rows (supervise 'answer_nothink': kshot2's P layout and weights) and R rows (supervise
'token_ids', kshot2_rthink.py), one pass. Row loss: kshot2's (sft_rows._row_nll, the weighted mean NLL within a row).
Pair term: for each pair line of a pair (built by kshot4_build.py: a weight-1 line whose true direction differs between
s and s+b, both up / down, both changes >= 1e-3), at that line's direction token, the three-way normalised
log-probabilities over ' up' / ' down' / ' same' (log-softmax over the head's logits of the three tokens);
d_s = log p(true_s | prompt_s) - log p(true_sb | prompt_s), d_sb = log p(true_sb | prompt_sb) - log p(true_s | prompt_sb);
loss -log sigmoid(d_s + d_sb), weight 1, added outside the per-row weighted mean: the step objective is
(sum of row losses + sum of pair-line losses) / rows in the step. Both rows of a pair are in one step, on one rank.
The gradient is exact without holding both rows' graphs at once: a no-grad pass gives D = d_s + d_sb per line; each
row's backward then carries sigmoid(-D) * (-d_side) (the derivative of -log sigmoid(D) with respect to that row's d),
the parameters unchanged between the two passes.
Steps: units (a pair = its 2 rows, any other row = 1) in a seeded shuffle, packed into steps of --rows-per-step rows
(a pair never split); within a step, units go to the rank with the fewest rows so far (largest first). AdamW (kshot2's:
betas .9/.999, eps 1e-8, weight decay .01), lr --lr, linear warm-up over --warmup of the steps then cosine to 0, grad
clip 1, temperature 1. Checkpoint (adapter, optimiser, scheduler, rng) every --save-every steps and at the end, resumed
on restart; the final adapter in RUN_DIR/final, then RUN_DIR/DONE.
"""
import argparse
import collections
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
WORDS = ("up", "down", "same")


def logprobs_cands(policy, prompt_ids, completion_ids, T, positions, cands):
    """Policy.logprobs (the trainer's own path: the trunk once, the head and the loss in checkpointed chunks) plus the
    three-way log-softmax over the candidate tokens' logits at the given completion positions."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    P, C = len(prompt_ids), len(completion_ids)
    ids = torch.tensor([list(prompt_ids) + list(completion_ids)], device=policy.device)
    policy._ckpt_state["tokens"] = P + C
    hid = policy.trunk(input_ids=ids, use_cache=False).last_hidden_state[0, P - 1:P - 1 + C]
    tgt = torch.tensor(list(completion_ids), device=policy.device)
    step = int(policy.cfg["grpo"].get("logit_chunk") or C) or C
    head = policy.head

    def chunk_lp(h, t):
        return -F.cross_entropy(head(h).float() / T, t, reduction="none")

    parts = []
    for s in range(0, C, step):
        h, t = hid[s:s + step], tgt[s:s + step]
        parts.append(checkpoint(chunk_lp, h, t, use_reentrant=False) if torch.is_grad_enabled() else chunk_lp(h, t))
    lp = torch.cat(parts)
    l3 = None
    if positions:
        hs = hid[torch.tensor(positions, device=policy.device)]
        l3 = torch.log_softmax(head(hs).float()[:, cands] / T, -1)
    return lp, l3


def pair_positions(tok, row, sample, cands, C):
    """{metric: (completion index, true word index, other word index)} of the row's pair lines: the token holding the
    direction word's first character, which must be that word's candidate token."""
    lines = (row.get("kshot4") or {}).get("pair_lines") or []
    if not lines:
        return {}
    content = row["messages"][2]["content"]
    offs = tok(content + "<|im_end|>", add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    out = {}
    for pl in lines:
        a = pl["span"][0]
        i = next((j for j, (x, y) in enumerate(offs) if x <= a < y), None)
        if i is None or i >= len(sample["completion_ids"]) or sample["completion_ids"][i] != cands[WORDS.index(pl["true"])]:
            C["pair line not at its candidate token"] += 1
            continue
        out[pl["metric"]] = (i, WORDS.index(pl["true"]), WORDS.index(pl["other"]))
    return out


def plan_steps(rows, rows_per_step, seed, world):
    """[[units of rank 0, units of rank 1, ...] per step]; a unit = a list of row indices (a pair: s first, then sb)."""
    units, pairs = [], collections.defaultdict(list)
    for i, r in enumerate(rows):
        k = r.get("kshot4") or {}
        if k.get("kind") == "pair" and k.get("pair_id"):
            pairs[k["pair_id"]].append(i)
        else:
            units.append([i])
    for pid, idx in sorted(pairs.items()):
        if len(idx) != 2:
            raise SystemExit("pair %s has %d rows" % (pid, len(idx)))
        idx.sort(key=lambda i: rows[i]["kshot4"]["side"] != "s")
        units.append(idx)
    random.Random("kshot4-order|%d" % seed).shuffle(units)
    steps, cur, n = [], [], 0
    for u in units:
        if n + len(u) > rows_per_step and cur:
            steps.append(cur)
            cur, n = [], 0
        cur.append(u)
        n += len(u)
    if cur:
        steps.append(cur)
    out = []
    for st in steps:
        per, load = [[] for _ in range(world)], [0] * world
        for u in sorted(st, key=len, reverse=True):
            r = min(range(world), key=lambda j: (load[j], j))
            per[r].append(u)
            load[r] += len(u)
        out.append(per)
    return out, len(units), len(pairs)


def check_rows(a):
    from transformers import AutoTokenizer
    from llm_finetune.rl_dataxp.sft_rows import row_sample
    tok = AutoTokenizer.from_pretrained(a.model)
    cands = [tok.encode(" " + w, add_special_tokens=False) for w in WORDS]
    if any(len(c) != 1 for c in cands):
        raise SystemExit("candidate words are not single tokens: %s" % cands)
    cands = [c[0] for c in cands]
    rows = []
    for p in a.rows:
        rows += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    steps, n_units, n_pairs = plan_steps(rows, a.rows_per_step, a.seed, 4)
    C = collections.Counter()
    longest, lines = 0, 0
    for i, r in enumerate(rows):
        smp = row_sample(r, tok)
        longest = max(longest, len(smp["prompt_ids"]) + len(smp["completion_ids"]))
        want = len((r.get("kshot4") or {}).get("pair_lines") or [])
        got = len(pair_positions(tok, r, smp, cands, C))
        lines += got
        C["rows with pair lines"] += bool(want)
    sizes = collections.Counter(sum(len(u) for per in st for u in per) for st in steps)
    print("CHECK rows %d, pairs %d, other units %d, steps %d (rows per step %s), longest row %d tokens, pair lines "
          "located %d, counts %s" % (len(rows), n_pairs, n_units - n_pairs, len(steps), dict(sizes), longest, lines,
                                     dict(C)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--rows-per-step", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--check-rows", action="store_true", help="CPU only: plan the steps, tokenise every row, locate "
                    "the pair lines, print the counts; no model")
    a = ap.parse_args()
    if a.check_rows:
        return check_rows(a)
    import torch
    from transformers import AutoTokenizer
    from llm_finetune.rl_dataxp import trainer as TR
    from llm_finetune.rl_dataxp.sft_rows import SFT_DEFAULTS, _row_nll, lr_factor, row_sample
    cfg = TR.load_config(a.config, [])
    cfg["run_dir"] = a.run_dir
    cfg["model"]["path"] = a.model
    cfg["policy"]["init_adapter"] = a.init_adapter
    cfg["grpo"]["kl_reference"] = "base"
    cfg["checkpoint"] = {"keep_last": 1, "keep_adapter_every": 10 ** 9, "keep_adapter_steps": []}
    dist = TR.Dist(int(cfg["dist"]["timeout_min"]))
    rank = dist.rank

    def log(msg):
        if rank == 0:
            line = "%s %s" % (time.strftime("%F %T"), msg)
            print(line, flush=True)
            with open(os.path.join(a.run_dir, "LOG.txt"), "a") as f:
                f.write(line + "\n")

    try:
        if rank == 0:
            os.makedirs(a.run_dir, exist_ok=True)
        dist.barrier()
        tok = AutoTokenizer.from_pretrained(a.model)
        cands = []
        for w in WORDS:
            t = tok.encode(" " + w, add_special_tokens=False)
            if len(t) != 1:
                raise SystemExit("' %s' is not one token: %s" % (w, t))
            cands.append(t[0])
        rows = []
        for p in a.rows:
            rows += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        C = collections.Counter()
        steps, n_units, n_pairs = plan_steps(rows, a.rows_per_step, a.seed, dist.world)
        log("kshot4 train: %d rows (%d pairs, %d other units), %d steps of <= %d rows, %d ranks; init adapter %s; "
            "rows %s" % (len(rows), n_pairs, n_units - n_pairs, len(steps), a.rows_per_step, dist.world,
                         a.init_adapter, " ".join(a.rows)))
        random.seed(a.seed + rank)
        torch.manual_seed(a.seed + rank)
        policy = TR.Policy(cfg, dist.device)
        dist.broadcast_params(policy.params)
        s = SFT_DEFAULTS
        opt = torch.optim.AdamW(policy.params, lr=a.lr, betas=tuple(float(b) for b in s["betas"]),
                                eps=float(s["eps"]), weight_decay=float(s["weight_decay"]))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: lr_factor(k, len(steps), a.warmup))
        start = TR.latest_ckpt(a.run_dir) or 0
        if start:
            TR.load_ckpt(a.run_dir, start, policy, opt, sched, dist)
            log("resumed at step %d" % start)
        else:
            log("adapter checksum at start %.9g" % policy.checksum())
        for k in range(start, len(steps)):
            t0 = time.time()
            mine = steps[k][rank]
            n_rows = sum(len(u) for per in steps[k] for u in per)
            st = torch.zeros(6, dtype=torch.float64, device=policy.device)  # rows, row loss, lines, pair loss, D>0, tok
            torch.cuda.reset_peak_memory_stats(policy.device)
            for u in mine:
                smps = []
                for i in u:
                    smp = row_sample(rows[i], tok)
                    smp["pair"] = pair_positions(tok, rows[i], smp, cands, C) if len(u) == 2 else {}
                    smps.append(smp)
                keys = sorted(set(smps[0]["pair"]) & set(smps[1]["pair"])) if len(u) == 2 else []
                if len(u) == 2 and len(keys) != max(len(smps[0]["pair"]), len(smps[1]["pair"])):
                    C["pair lines located on one side only"] += 1
                coef = None
                if keys:
                    with torch.no_grad():                    # pass 1: D per pair line
                        d = []
                        for smp in smps:
                            pos = [smp["pair"][m] for m in keys]
                            _, l3 = logprobs_cands(policy, smp["prompt_ids"], smp["completion_ids"], 1.0,
                                                   [p for p, _, _ in pos], cands)
                            d.append(torch.stack([l3[j, t] - l3[j, o] for j, (_, t, o) in enumerate(pos)]))
                        D = d[0] + d[1]
                        coef = torch.sigmoid(-D)
                        st[2] += len(keys)
                        st[3] += float(-torch.nn.functional.logsigmoid(D).sum())
                        st[4] += float((D > 0).sum())
                for smp in smps:                             # pass 2: row loss (+ the pair term's share), backward
                    pos = [smp["pair"][m] for m in keys] if coef is not None else []
                    lp, l3 = logprobs_cands(policy, smp["prompt_ids"], smp["completion_ids"], 1.0,
                                            [p for p, _, _ in pos], cands)
                    nll = _row_nll(lp, smp)[0]
                    obj = nll
                    if coef is not None:
                        dside = torch.stack([l3[j, t] - l3[j, o] for j, (_, t, o) in enumerate(pos)])
                        obj = obj + (coef * (-dside)).sum()
                    if not bool(torch.isfinite(obj)):
                        raise RuntimeError("non-finite loss on a row of %d + %d tokens" % (
                            len(smp["prompt_ids"]), len(smp["completion_ids"])))
                    (obj / n_rows).backward()
                    st[0] += 1
                    st[1] += float(nll.detach())
                    st[5] += len(smp["completion_ids"])
            dist.all_reduce_grads(policy.params)
            gn = float(torch.nn.utils.clip_grad_norm_(policy.params, 1.0))
            lr_now = sched.get_last_lr()[0]
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            dist.all_reduce_(st)
            peak = torch.tensor([torch.cuda.max_memory_allocated(policy.device) / 2 ** 30], dtype=torch.float64,
                                device=policy.device)
            dist.all_reduce_(peak, op="max")
            nl = float(st[2])
            m = {"step": k + 1, "rows": int(st[0]), "row_loss": float(st[1]) / max(1.0, float(st[0])),
                 "pair_lines": int(nl), "pair_loss": float(st[3]) / nl if nl else None,
                 "pair_D_pos": float(st[4]) / nl if nl else None, "tokens": int(st[5]), "grad_norm": gn,
                 "lr": lr_now, "peak_gib": round(float(peak[0]), 1), "t": round(time.time() - t0, 1),
                 "time": time.strftime("%F %T")}
            if rank == 0:
                with open(os.path.join(a.run_dir, "metrics.jsonl"), "a") as f:
                    f.write(json.dumps(m) + "\n")
            log("step %d/%d | row loss %.4f | pair lines %d loss %s D>0 %s | gn %.3f lr %.2e | rows %d tok %d | "
                "peak %.1f GiB | %.0f s" % (
                    k + 1, len(steps), m["row_loss"], m["pair_lines"],
                    "%.4f" % m["pair_loss"] if nl else "-", "%.3f" % m["pair_D_pos"] if nl else "-", gn, lr_now,
                    m["rows"], m["tokens"], m["peak_gib"], m["t"]))
            if (k + 1) % a.save_every == 0 or k + 1 == len(steps):
                TR.save_ckpt(a.run_dir, k + 1, policy, opt, sched, dist, {"steps": len(steps)}, 0.0, log)
                if rank == 0:
                    TR.prune_ckpts(a.run_dir, cfg, k + 1)
        cnt = torch.tensor([float(C[x]) for x in ("pair line not at its candidate token",
                                                  "pair lines located on one side only")],
                           dtype=torch.float64, device=policy.device)
        dist.all_reduce_(cnt)
        if rank == 0:
            policy.save_adapter(os.path.join(a.run_dir, "final"))
            json.dump({"steps": len(steps), "rows": len(rows), "init_adapter": a.init_adapter,
                       "lines_not_at_token": int(cnt[0]), "pairs_one_side": int(cnt[1]),
                       "time": time.strftime("%F %T")}, open(os.path.join(a.run_dir, "DONE"), "w"))
        log("KSHOT4_TRAIN_DONE %d steps; final adapter %s; pair lines not at their token %d (this run's steps only), "
            "pairs located on one side only %d" % (len(steps), os.path.join(a.run_dir, "final"), int(cnt[0]), int(cnt[1])))
        dist.barrier()
    except BaseException:
        if dist.world > 1:                                 # as sft_rows: leave at once, torchrun stops the rest
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        raise
    finally:
        dist.close()


if __name__ == "__main__":
    main()
