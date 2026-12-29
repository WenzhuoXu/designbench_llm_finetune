"""CPU walk of diag1 (walk_tlc17.py) before the GPU start: real slot sessions (harness workers, real solves) with stored 9B / 27B replies in place of the engine,
the trainer's _balance_batch / _compute_advantage on their rows, the slot table over three updates and its read-back. Writes only under $DOPT_B1_RUN."""
import asyncio, glob, json, os, random, re, sys, time, types
from collections import Counter, defaultdict
import numpy as np, torch
from tensordict import TensorDict
from transformers import AutoTokenizer
R9 = "/project/community/wxu2/dopt_b1_9b"
ARM = os.environ["WALK_ARM"]
import yaml
CF = yaml.safe_load(open(os.environ["IMPL"] + "/configs/b1_9b_diag1_%s.yaml" % ARM))
MODEL = R9 + "/merged_fcr1g17"
import dopt_rl.agent_loop as AL
import dopt_rl.agent_loop_tlc17 as T
import dopt_rl.pool_diag1 as PO
import dopt_rl.trainer_diag1 as TR
from dopt_rl import sampler_true as ST
RUN = os.environ["DOPT_B1_RUN"]
os.makedirs(RUN + "/anchor_texts", exist_ok=True)
NU = int(os.environ.get("WALK_UPDATES", "2"))
rng = random.Random(7)
tok = AutoTokenizer.from_pretrained(MODEL)
stored = defaultdict(list)
seen = set()
for l in open(R9 + "/pool_pkb1/pool.jsonl"):
    e = json.loads(l)
    if e["family_id"] == "T1pub" and e["upto"] > 0 and e["log"] not in seen and len([1 for x in stored[e["problem_id"]]]) < 40:
        seen.add(e["log"])
        L = [json.loads(x) for x in open(os.path.join(R9, "pool_pkb1", e["log"]))]
        for r in L[2:8]:
            if r.get("type") == "decision" and r["outcome"].get("kind") in ("solve", "divergence"):
                a = re.sub(r"PARENT:\s*#\d+", "PARENT: #0", r["reply"].get("answer") or "")
                if "ACTION" in a:
                    stored[e["problem_id"]].append(a)
print({k: len(v) for k, v in stored.items()})
lp = T.TlcAgentLoop.__new__(T.TlcAgentLoop)
lp.pp, lp.k, lp.k_dec_max, lp.cap, lp.rep_pen, lp.max_len = 1.5, 2, 3, 1024, 1.0, AL.MAX_MODEL_LEN
lp.model_path, lp.log_dir, lp.tokenizer = MODEL, RUN + "/rollouts", tok
CUR = {}
async def fake(self, rid, P, sp, budget, close_ids):
    info, sess = CUR[asyncio.current_task()]
    if sess == 3 or info.get("anchor"):
        ans = "no action here"
    elif info["family_id"] == "T1pub":
        ans = rng.choice(stored[info["problem_id"]])
    else:
        txt = tok.decode(P)
        dev = rng.choice(sorted(set(re.findall(r"\bX\w*\.M\w+", txt))) or ["M1"])
        ans = "Widen the device.\nACTION: SET_W(%s, %.2f)\nPARENT: #0" % (dev, rng.choice([1, 2, 5, 20, 60]))
    think = tok.encode("short stored thought", add_special_tokens=False) * 5
    a = tok.encode(ans, add_special_tokens=False)
    th = think + [248069]
    return {"think": th, "tl": [-.1] * len(th), "close": [], "ans": a, "al": [-.1] * len(a), "n_req": 2, "xfs": [{}, {}], "hidden_stop": 0,
            "kept": ST.empty(len(th) + len(a)),
            "reply": {"model": "b1_learner", "seed": None, "latency_s": 0.0, "reasoning": "short stored thought", "answer": ans, "think_end": "budget" if sess == 2 else "closed",
                      "think_tokens": 8000 if sess == 2 else len(think), "think_budget": budget, "forced_close": False, "finish_reason": "stop", "prompt_tokens": len(P),
                      "answer_tokens": len(a), "ids_method": ["server", "server"], "usage": None, "error": None}}
T.TlcAgentLoop._decide2 = fake
cfg = {"dopt_fixed_pkb1": R9 + "/pool_pkb1/pool.jsonl", "dopt_t1s_pool": R9 + "/pool_t1s8v/pool.jsonl", "dopt_diag_anchors": CF["data"]["dopt_diag_anchors"],
       "dopt_anchor_pool": R9 + "/mfr1_prep/anchor_t2pub/pool.jsonl", "train_batch_size": 120, "seed": 0}
ds = PO.DiagPoolDataset([], None, None, cfg)
STORE = {}
def nest(xs): return torch.nested.as_nested_tensor([torch.as_tensor(x) for x in xs], layout=torch.jagged)
class TQ:
    @staticmethod
    def kv_batch_get(keys, partition_id=None, select_fields=None):
        return TensorDict({f: nest([STORE[k][f] for k in keys]) for f in select_fields}, batch_size=len(keys))
    @staticmethod
    def kv_batch_put(keys, partition_id=None, fields=None, tags=None):
        STORE["_put"] = (list(keys), fields); return types.SimpleNamespace(fields=list(fields.keys()))
import dopt_rl.trainer_tlc17 as T17
TR.tq = T17.tq = TQ
T17._extra_fields = lambda pid, keys: [STORE[k]["ef"] for k in keys]
T17.PPOTrainerSync._balance_batch = lambda self, b, m, logging_prefix="", keep_minibatch=False: b
tr = TR.DiagTrainerSync.__new__(TR.DiagTrainerSync)
tr.beta_kl, tr.beta_anc, tr.u_bad, tr.dopt_run, tr.tokenizer, tr.train_dataset, tr._cached_step = *[float(CF["dopt"]["mpr"][k]) for k in ("beta_kl", "beta_anc", "u_bad")], RUN, tok, ds, True
tr.adv_form, tr.keep_at, tr._sig = CF["dopt"]["diag"]["advantage"], set(CF["dopt"]["diag"]["keep"]), {}
tr.scale_path = RUN + "/gpk_scale.json"
async def one(info, uid, sess, step):
    CUR[asyncio.current_task()] = (info, sess)
    return await lp.run({"temperature": 1.0, "top_p": .95, "top_k": 20, "logprobs": True}, extra_info=info, uid=uid, session_id=sess, global_steps=step)
async def update(step):
    t0 = time.time()
    items = [ds[(step - 1) * 120 + i] for i in range(120)]
    SL = set(json.loads(os.environ.get("WALK_SLOTS", "[0,1,2,3,4,5,6,7,8,48,49]")))
    items = [x for x in items if not x["extra_info"].get("tlc") or x["extra_info"]["tlc"]["slot"] in SL]
    if step > 1:
        items = [x for x in items if x["extra_info"].get("tlc")] + [x for x in items if x["extra_info"].get("anchor")][:8]
    jobs = [(x["extra_info"], f"u{step}i{i:03d}", s) for i, x in enumerate(items) for s in (range(4) if x["extra_info"].get("tlc") else (0,))]
    outs = await asyncio.gather(*[one(a, b, c, step) for a, b, c in jobs])
    keys = []
    print("sessions", len(jobs), "no rows", sum(1 for o in outs if not o), "%.0f s" % (time.time() - t0))
    for (info, uid, s), o in zip(jobs, outs):
        if not o:
            print("  NO ROW", info["stratum"], info["problem_id"], info.get("tlc")); continue
        k = f"{uid}_{s}_0"; keys.append(k)
        STORE[k] = {"ef": o[0].extra_fields, "response_mask": o[0].response_mask, "responses": o[0].response_ids}
    from transfer_queue import KVBatchMeta
    b = KVBatchMeta(partition_id="train", keys=keys, tags=[{"seq_len": 1} for _ in keys])
    tr.global_steps = step
    m = {}
    b = tr._balance_batch(b, m)
    await asyncio.to_thread(tr._compute_advantage, b, m)      # the solves finish on this loop meanwhile
    ks, f = STORE["_put"]
    print({k: round(float(f[k].values().abs().sum()), 4) for k in f.keys()})
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k.startswith("tlc/")})
    t = [STORE[k]["ef"]["dopt"]["tlc"] for k in keys if "tlc" in STORE[k]["ef"]["dopt"]]
    for i, r in enumerate(tr._tlc["rows"]):
        if r.get("tlc") and False: pass
    print("kinds", Counter((r["tlc"]["cell"], r["kind"]) for r in tr._tlc["rows"] if r.get("tlc")))
    for c in PO.T1, PO.T1S:
        for x in [x for x in t if x["cell"] == c and x.get("valued")][:7]:
            print("  ", x["problem_id"][-30:], x["c0"], round(x["L"], 4), x.get("Lp"), round(x["p"], 4), x["feas"], x["s"], x["failure"])
    rec = [json.loads(l) for l in open(RUN + "/tlc17_records.jsonl")][-1]
    for r in rec["rows"]:
        print("  ", r["slot"], r["sess"], r["kind"], r["think_end"], r["problem_id"][-24:], "L", r["L"], "Lp", r["Lp"], "aL", r["aL"], "u", r["u"], "Ts", (r["s"] or {}).get("Ts"), "late", (r["s"] or {}).get("late_err"))
    print("signals", json.dumps(tr._sig))
    for c in PO.T1, PO.T1S:
        x = [r["aL"] for r in rec["rows"] if r["aL"] is not None and r["slot"] in ([48, 49] if c == PO.T1S else range(48))]
        print("  aL rms", c, len(x), round(float(np.sqrt(np.mean(np.square(x)))), 4) if x else None, "max", max(map(abs, x), default=None))
    f = STORE["_put"][1]
    print("anchor marks", Counter((STORE[k]["ef"]["dopt"].get("family_id") or "?", round(float(f["sgo_b"][i][0]), 2)) for i, k in enumerate(STORE["_put"][0]) if float(f["sgo_b"][i][0]) > 0),
          "weight sum by mark", {m: round(sum(float(f["rollout_is_weights"][i].sum()) for i in range(len(STORE["_put"][0])) if abs(float(f["sgo_b"][i][0]) - m) < .04) / rec["N"], 6) for m in (.1, .2, .3, .4)})
    print({k: v for k, v in rec["cells"]["T1pub|repair"].items()}); print(rec["progress"])
    print("circuits", Counter(s["base"]["problem_id"] for s in ds.slots if s["cell"] == PO.T1)); print("slots", Counter((s["cell"], s["calls"], s["upto"], s["held"]) for s in ds.slots), "files", len(glob.glob(RUN + "/chains/*/*")))
async def main():
    for st in range(1, NU + 1):
        await update(st)
    d2 = PO.DiagPoolDataset([], None, None, cfg)
    assert d2.sync(NU) and not d2.sync(NU)
    for i in range(120):
        assert json.dumps(ds[NU * 120 + i]["extra_info"], sort_keys=True) == json.dumps(d2[NU * 120 + i]["extra_info"], sort_keys=True), i
    print("table read back: the next draw is the same, item by item")
    os._exit(0)
asyncio.run(main())
