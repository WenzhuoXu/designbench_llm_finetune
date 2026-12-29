"""CPU walk of diag2 before the GPU start: the installed agent loop's sessions (harness workers, real T4 solves and finishes) with stored replies in place of the engine, the trainer's
_balance_batch / _compute_advantage / _update_actor record on their rows, the sampler state through a StatefulDataLoader. Writes only under $DOPT_B1_RUN."""
import asyncio, json, os, random, sys, time, types
from collections import Counter, defaultdict
import numpy as np, torch, yaml
from tensordict import TensorDict
from transformers import AutoTokenizer
R9 = "/project/community/wxu2/dopt_b1_9b"
CF = yaml.safe_load(open(os.environ["IMPL"] + "/configs/b1_9b_diag2_t4_unpin.yaml"))
MODEL = R9 + "/merged_fcr1g17"
import dopt_rl.agent_loop as AL
import dopt_rl.pool_diag2 as PO
import dopt_rl.trainer_diag2 as TR
import dopt_rl.losses_diag2 as LD
from dopt_rl import sampler_true as ST
from torchdata.stateful_dataloader import StatefulDataLoader
from transfer_queue import KVBatchMeta
RUN = os.environ["DOPT_B1_RUN"]
for d in ("anchor_texts", "rollouts", "logs"):
    os.makedirs(f"{RUN}/{d}", exist_ok=True)
NU, NP, NS_ = int(os.environ.get("WALK_UPDATES", "2")), int(os.environ.get("WALK_PAID", "8")), int(os.environ.get("WALK_SIB", "8"))
BUDGET_ALL = os.environ.get("WALK_BUDGET", "0") == "1"       # every reply at the think budget: the records the think stop reads
rng = random.Random(7)
tok = AutoTokenizer.from_pretrained(MODEL)
cfg = {"dopt_t4_pools": os.environ["DOPT_DIAG2_T4_POOLS"], "dopt_t4_witness": os.environ["DOPT_DIAG2_T4_WITNESS"], "dopt_fixed_pkb1": os.environ["DOPT_GPK_FIXED_PKB1"],
       "dopt_anchor_pool": os.environ["DOPT_SGO_T2PUB_ANCHORS"], "train_batch_size": 120, "seed": 0}
ds = PO.Diag2PoolDataset([], None, None, cfg)
lp = AL.DoptB1AgentLoop.__new__(AL.DoptB1AgentLoop)
lp.pp, lp.k, lp.k_dec_max, lp.cap, lp.rep_pen, lp.max_len = 1.5, 2, 3, 1024, 1.0, AL.MAX_MODEL_LEN
lp.model_path, lp.log_dir, lp.tokenizer = MODEL, RUN + "/rollouts", tok
CUR, REPL = {}, {}
def replies(info):
    """The stored answers of the start's own episode, from the start's decision on (their PARENT ids exist there), then the earlier ones."""
    if info["log"] not in REPL:
        REPL[info["log"]] = [r["reply"].get("answer") or "" for r in map(json.loads, open(info["log"])) if r.get("type") == "decision" and r.get("reply")]
    L, u = REPL[info["log"]], int(info["upto"])
    return [a for a in L[u:] + L[:u] if "ACTION" in a] or ["no action here"]
async def fake(self, rid, P, sp, budget, close_ids):
    info, sess, n = CUR[asyncio.current_task()]
    CUR[asyncio.current_task()][2] += 1
    if info.get("anchor") or sess == 3:
        ans = "no action here"
    else:
        L = replies(info)
        ans = L[(sess + 2 * n) % min(len(L), 9)]
    bud = BUDGET_ALL or sess == 2
    think = tok.encode("short stored thought", add_special_tokens=False) * 5
    a = tok.encode(ans, add_special_tokens=False)
    th = think + [248069]
    nt = 8000 if bud else (7200 if sess == 5 else len(think))
    return {"think": th, "tl": [-.1] * len(th), "close": [], "ans": a, "al": [-.1] * len(a), "n_req": 2, "xfs": [{}, {}], "hidden_stop": 0, "kept": ST.empty(len(th) + len(a)),
            "reply": {"model": "b1_learner", "seed": None, "latency_s": 0.0, "reasoning": "short stored thought", "answer": ans, "think_end": "budget" if bud else "closed",
                      "think_tokens": nt, "think_budget": budget, "forced_close": False, "finish_reason": "stop", "prompt_tokens": len(P),
                      "answer_tokens": len(a), "ids_method": ["server", "server"], "usage": None, "error": None}}
AL.DoptB1AgentLoop._decide2 = fake
STORE = {}
def nest(xs): return torch.nested.as_nested_tensor([torch.as_tensor(x) for x in xs], layout=torch.jagged)
class TQ:
    @staticmethod
    def kv_batch_get(keys, partition_id=None, select_fields=None):
        return TensorDict({f: nest([STORE[k][f] for k in keys]) for f in select_fields}, batch_size=len(keys))
    @staticmethod
    def kv_batch_put(keys, partition_id=None, fields=None, tags=None):
        STORE["_put"] = (list(keys), fields); return types.SimpleNamespace(fields=list(fields.keys()))
    @staticmethod
    def kv_clear(keys, partition_id=None):
        STORE["_clear"] = list(keys)
TR.tq = TQ
TR._extra_fields = lambda pid, keys: [STORE[k]["ef"] for k in keys]
TR.PPOTrainerSync._balance_batch = lambda self, b, m, logging_prefix="", keep_minibatch=False: b
def fake_early(self, pid, keys, tags, efs, batch, m):       # the reference pass on the kept rows, as mpr1's _sgo_early orders it
    _, _, keep = self._keep_index(TR._row_table(keys, efs), efs)
    b = KVBatchMeta(partition_id=pid, keys=[keys[i] for i in keep], tags=[tags[i] for i in keep])
    self._early = {"batch": b, "keys": set(b.keys), "old": True, "ref": True}
    return True
TR.Diag2TrainerSync._sgo_early = fake_early
def fake_actor(self, batch, metrics):                        # the loss on the batch's fields with random log-probs: writes kl_terms.jsonl as the worker does
    keys, f = STORE["_put"]
    json.dump({"update": int(self.global_steps)}, open(RUN + "/update_mark.json", "w"))
    pad = lambda x: torch.nn.utils.rnn.pad_sequence([torch.as_tensor(v).float() for v in x], batch_first=True)          # noqa: E731
    F = {k: pad([f[k][i] for i in range(len(keys))]) for k in f.keys()}
    mask = pad([STORE[k]["response_mask"] for k in keys])
    from dopt_rl import losses_sgo as LS
    from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn
    import verl.workers.utils.losses as VL
    g = torch.Generator().manual_seed(int(self.global_steps))
    ref = -torch.rand(mask.shape, generator=g) * mask
    lp_ = (ref + .02 * torch.randn(mask.shape, generator=g) * mask).requires_grad_(True)
    LS._ST["extra"], LS._ST["pad"] = {"sgo_b": F["sgo_b"]}, ref.clone()
    c = types.SimpleNamespace(global_batch_info={"dp_size": 1, "batch_num_tokens": float(mask.sum())})
    pg, _ = get_policy_loss_fn("dopt_diag1")(old_log_prob=ref, log_prob=lp_, advantages=F["advantages"], response_mask=mask, loss_agg_mode="token-mean", config=c, rollout_is_weights=F["rollout_is_weights"])
    kl = agg_loss(loss_mat=VL.kl_penalty(logprob=lp_, ref_logprob=ref, kl_penalty="low_var_kl"), loss_mask=mask, loss_agg_mode="token-mean", **c.global_batch_info)
    (pg + kl).backward()
    z = lp_.grad.abs().sum(1)
    adv = F["advantages"].abs().sum(1)
    marks = F["sgo_b"][:, 0]
    assert float(z[(marks < 0) & (adv == 0)].abs().sum()) == 0.0, "a zero-advantage paid row gets a gradient"
    metrics.update({"actor/pg_loss": float(pg), "actor/kl_loss": float(kl), "actor/loss": float(pg + kl), "actor/grad_norm": float(lp_.grad.norm()), "actor/lr": 1e-5})
    print("  actor: rows", len(keys), "zero-A paid rows without gradient", int(((marks < 0) & (adv == 0)).sum()))
    return batch
TR.MprTrainerSync._update_actor = fake_actor
class Sleepy:                                                # the deferred files are written by this loop: the wait runs in a thread below
    pass
tr = TR.Diag2TrainerSync.__new__(TR.Diag2TrainerSync)
M = CF["dopt"]["mpr"]
tr.beta_kl, tr.beta_anc, tr.u_bad, tr.dopt_run, tr.tokenizer, tr.train_dataset = float(M["beta_kl"]), float(M["beta_anc"]), float(M["u_bad"]), RUN, tok, ds
tr.keep_at, tr._sig, tr._d2, tr._dw_thread, tr.dopt_mode, tr._cached_step = CF["dopt"]["diag"]["keep"], {}, {}, None, "gpg", False
tr.scale_path = RUN + "/gpk_scale.json"
tr._save_rollout_cache = lambda pid, keys, tags: None
SCHED_PAID = [i for i, s in enumerate(PO.SCHED) if s.startswith("paid#")]
REPP = [i for i in SCHED_PAID if PO.SCHED[i].endswith("repair")]
async def one(info, uid, sess, step):
    CUR[asyncio.current_task()] = [info, sess, 0]
    return await lp.run({"temperature": 1.0, "top_p": .95, "top_k": 20, "logprobs": True}, extra_info=info, uid=uid, session_id=sess, global_steps=step)
async def update(step):
    t0 = time.time()
    items = [ds[(step - 1) * 120 + i] for i in range(120)]
    pick = set([i for i in SCHED_PAID if i not in REPP][:NP - NP // 4] + REPP[:NP // 4]) | set([i for i, s in enumerate(PO.SCHED) if s.startswith("anchor#")][:12])
    jobs = [(items[i]["extra_info"], f"u{step}i{i:03d}", s) for i in sorted(pick) for s in (range(NS_) if i in SCHED_PAID else (0, 1))]
    outs = await asyncio.gather(*[one(a, b, c, step) for a, b, c in jobs])
    keys = []
    print(f"update {step}: sessions {len(jobs)} without rows {sum(1 for o in outs if not o)} (24 expected: second sessions of anchors = {sum(1 for a, _, c in jobs if a.get('anchor') and c)}) {time.time() - t0:.0f} s")
    for (info, uid, s), o in zip(jobs, outs):
        if not o:
            if not (info.get("anchor") and s):
                print("  NO ROW", info["stratum"], info["problem_id"], s)
            continue
        for q, x in enumerate(o):
            k = f"{uid}_{s}_{q}"
            keys.append(k)
            STORE[k] = {"ef": x.extra_fields, "response_mask": x.response_mask, "responses": x.response_ids}
    tr.global_steps = step
    m = {}
    b = KVBatchMeta(partition_id="train", keys=keys, tags=[{"seq_len": 1} for _ in keys])
    b = await asyncio.to_thread(tr._balance_batch, b, m)      # the finishes end on this loop meanwhile
    assert m.get("gpk/early_used") == 1.0, "the early passes' rows differ from the kept rows"
    b = await asyncio.to_thread(tr._compute_advantage, b, m)
    ks, f = STORE["_put"]
    tr._update_actor(b, m)
    N = sum(int(sum(STORE[k]["response_mask"])) for k in ks)
    W = defaultdict(float)
    for i, k in enumerate(ks):
        W[round(float(f["sgo_b"][i][0]), 2)] += float(f["rollout_is_weights"][i].sum()) / N
    print("  rows of the batch", len(ks), "of", len(keys), "| KL weight by mark", {k: round(v, 6) for k, v in sorted(W.items())}, "| sum of A x N / N", round(sum(float(f["advantages"][i].sum()) for i in range(len(ks))) / N, 6))
    assert all(k.endswith("_0") for k in ks)
    r = json.loads(open(RUN + "/diag2_updates.jsonl").readlines()[-1])
    for c, v in r["cells"].items():
        print("  ", c, json.dumps(v))
    print("  scale", json.dumps(r["scale"]), "Z_on", r["Z_on"], "Z_anc", r["Z_anc"], "think", r["think_budget"], r["think_budget_n"])
    print("  kl", json.dumps(r["kl"]), "pg", r["pg_loss"], "kl_loss", r["kl_loss"])
    s = sum(v["loss"] for v in r["kl"].values())
    assert abs(s - r["kl_loss"]) < 1e-6 * max(1, abs(s)) + 1e-7, (s, r["kl_loss"])
    L = [json.loads(x) for x in open(RUN + "/diag2_rows.jsonl")]
    for z in [z for z in L if z["step"] == step][:20]:
        print("    ", z["cell"], z["board"], "n", z["n"], z["cls"], "s", z["sess"], z["kind"], z["think_end"], z["think"], "turns", z["turns"], "G", z["Gp"], "D", z["D"], "pv", z["pv"], "infra", z["infra"], "x %.4f u %.4f A %.4f" % (z["x"], z["u"], z["A"]))
def loader_state():
    """data.pt: the state of a StatefulDataLoader over the data set after 3 updates gives the next draws again; a rollout cache's state put in after the iterator exists stays."""
    mk = lambda: PO.Diag2PoolDataset([], None, None, cfg)                                  # noqa: E731
    col = lambda b: [json.dumps(x["extra_info"], sort_keys=True) for x in b]                # noqa: E731
    a = mk()
    La = StatefulDataLoader(a, batch_size=120, num_workers=0, collate_fn=col)
    it = iter(La)
    for _ in range(3):
        next(it); a.end_update()
    path = RUN + "/data.pt"
    torch.save(La.state_dict(), path)
    n4 = next(it); snap = a.state_dict(); a.end_update(); n5 = next(it)
    b = mk()
    Lb = StatefulDataLoader(b, batch_size=120, num_workers=0, collate_fn=col)
    Lb.load_state_dict(torch.load(path, weights_only=False))
    ib = iter(Lb)
    assert b.update == 3 and next(ib) == n4, "data.pt"
    b.end_update()
    assert next(ib) == n5
    c = mk()                                                 # restart with update 4's rollout on disk: iterator first (prepare_step), then the cache's state
    Lc = StatefulDataLoader(c, batch_size=120, num_workers=0, collate_fn=col)
    Lc.load_state_dict(torch.load(path, weights_only=False))
    ic = iter(Lc)
    assert c.update == 3
    c.load_state_dict(snap); c.end_update()
    assert c.update == 4 and next(ic) == n5, "cached rollout"
    torch.save(Lc.state_dict(), path)
    print("sampler state: data.pt and rollout cache give the same later draws")
async def main():
    loader_state()
    for st in range(1, NU + 1):
        await update(st)
    print(open(RUN + "/progress.jsonl").read()[-900:])
    print("walk ok")
    sys.stdout.flush()
    os._exit(0)
asyncio.run(main())
