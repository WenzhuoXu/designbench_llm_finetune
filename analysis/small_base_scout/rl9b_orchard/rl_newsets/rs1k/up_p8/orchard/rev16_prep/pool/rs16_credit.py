"""rs16_credit.py POOL CACHE_PT MPR_RECORDS N OUT (verl python, PYTHONPATH = harness_rs1:impl_rev16, CPU): rows, tokens and term weights of a
rev16 update by kind of row, through trainer_rev16.py's own _balance_batch and _compute_advantage.

Input rows: every row of one stored stage-15 update (rollout cache) with its values (mpr_records.jsonl). Fixed starts and anchors as stored.
Each mixed start becomes a reverse start: k drawn as pool_rev16 draws it (uniform over the cell's live k in POOL), its own sessions cut at k
counted calls (own sessions 0, 1 stand in for the missing 6, 7), the stored value kept as a stand-in for the value of the cut window. N draws."""
import collections
import json
import logging
import random
import sys
import tempfile
import time

import numpy as np
import torch
from transfer_queue import KVBatchMeta

import dopt_rl.trainer as T0
import dopt_rl.trainer_rev16 as T
from dopt_rl.pool_rev16 import RevPoolDataset
from verl.utils.tensordict_utils import list_of_dict_to_tensordict

pool, cache, recs, n, out = sys.argv[1:6]
R9 = "/project/community/wxu2/dopt_b1_9b"
ds = RevPoolDataset(None, config={"train_batch_size": 96, "seed": 0, "dopt_reverse_pool": pool + "/pool.jsonl", "dopt_fixed_new": pool + "/fixed_new.jsonl",
                                  "dopt_fixed_27b": pool + "/fixed_27b.jsonl", "dopt_fixed_pkb1": R9 + "/pool_pkb1/pool.jsonl",
                                  "dopt_anchor_pool": R9 + "/mfr1_prep/anchor_t2pub/pool.jsonl", "dopt_t3_anchor_pool": R9 + "/pool_pkb1/pool.jsonl"})
ks = {c: sorted(ds._live_k(c)) for c in ("T4|improve", "T4|repair", "T1pub|repair", "T1pub|improve")}
C = torch.load(cache, weights_only=False, map_location="cpu")
step = int(C["global_steps"])
val = {(t["uid"], int(t["sess"])): t for r in map(json.loads, open(recs)) if r["step"] == step for t in r["trajectories"]}
base = {}
for k, r in zip(C["keys"], C["rows"]):
    e = r["extra_fields"]
    e = getattr(e, "data", e)
    base[k] = ({"responses": r["responses"], "response_mask": r["response_mask"]}, json.loads(json.dumps(e, default=str)))
del C
print("update", step, "rows", len(base), "live k", ks, flush=True)
S = collections.defaultdict(list)
for k, (_t, e) in base.items():
    u, s, j = T0.parse_key(k)
    S[(u, int(s))].append((int(e["dopt"].get("j", j)), k))
STORE = {}


class TQ:
    @staticmethod
    def kv_batch_get(keys, partition_id=None, select_fields=None):
        return list_of_dict_to_tensordict([{f: STORE[k][f] for f in select_fields} for k in keys])

    @staticmethod
    def kv_batch_put(keys, partition_id=None, fields=None, tags=None):
        for i, k in enumerate(keys):
            for f in fields.keys():
                STORE[k][f] = fields[f][i]
        return KVBatchMeta(partition_id=partition_id, keys=list(keys), tags=[{} for _ in keys], fields=list(fields.keys()))

    @staticmethod
    def kv_clear(keys, partition_id=None):
        for k in keys:
            STORE.pop(k)


T.tq = T0.tq = TQ
T.PPOTrainerSync._balance_batch = lambda self, new, metrics, **kw: new
rng, rows_out = random.Random(0), []
for it in range(int(n)):
    STORE.clear()
    kv = {}
    for (u, s), js in sorted(S.items()):
        js.sort()
        d0 = base[js[0][1]][1]["dopt"]
        g = d0.get("sgo") or {}
        rev = g.get("half") == "bridge"
        if rev and (g.get("guided") is not None or g.get("chain") or s > 5):
            continue
        for s1 in ([s, s + 6] if rev and s < 2 else [s]):
            for j, k in js:
                ten, e = base[k]
                e = json.loads(json.dumps(e))
                d = e["dopt"]
                d.pop("defer", None)
                if rev:
                    w = kv.setdefault(u, rng.choice(ks[g["cell"]]))
                    if int(d["c"]) >= w:
                        break
                    d["k_calls"] = w
                    d["sgo"] = dict(d["sgo"], half="reverse", R_T=1e9)
                if j == 0 and not d.get("kl_anchor"):
                    v = val.get((u, s)) or {}
                    d.update({"Gp": float(v.get("G") or 0.0), "D": float(v.get("D") or 0.0), "pv": True})
                STORE[f"{u}_{s1}_{j}"] = {**ten, "extra_fields": e}
    tr = object.__new__(T.RevTrainerSync)
    run = tempfile.mkdtemp()
    import os
    os.environ["DOPT_B1_RUN"] = run
    os.makedirs(run + "/anchor_texts")
    tok = type("K", (), {"decode": staticmethod(lambda ids, **k: "")})()
    tr.__dict__.update(global_steps=1, dopt_run=run, beta_kl=T.BETA_KL, beta_anc=T.BETA_ANC, u_bad=T.U_BAD, stop_id=248069, eos_ids={248046}, _piece={},
                       sig_path=run + "/sig.json", scale_path=run + "/scale.json", _gpk_rows={}, _gpk_rec={}, _early=None, _cached_step=True, dopt_mode="gpg",
                       train_dataset=None, tokenizer=tok)
    keys = list(STORE)
    m, t0 = {}, time.time()
    b = tr._balance_batch(KVBatchMeta(partition_id="p", keys=keys, tags=[{} for _ in keys]), m)
    want = sum(1 for k in keys if (STORE.get(k) is not None))
    b = tr._compute_advantage(b, m)
    # the rule, read back from the written fields
    N = sum(float(STORE[k]["response_mask"].sum()) for k in b.keys)
    seen = collections.defaultdict(list)
    for k in b.keys:
        u, s, j = T0.parse_key(k)
        x = STORE[k]
        a, w, mk = x["advantages"].double() / N, x["rollout_is_weights"].double() / N, x["response_mask"].bool()
        assert float((a[mk].max() - a[mk].min()).abs()) < 1e-12 and float(a[~mk].abs().sum()) == 0.0
        seen[(u, s)].append((int(j), float(a[mk][0]), float(w[mk][0]), x["extra_fields"]["dopt"]))
    unit = [v[0][2] for v in seen.values() if (v[0][3].get("sgo") or {}).get("half") == "fixed" and v[0][2] > 0][0]     # beta_kl / Z
    for v in seen.values():
        d = v[0][3]
        if d.get("kl_anchor"):
            continue
        L = len(v)
        every = d["sgo"]["half"] == "reverse" and d["k_calls"] >= 2
        assert every or L == 1
        assert len({round(a, 18) for _, a, _, _ in v}) == 1 and all(w == 0.0 or abs(w * L / unit - 1) < 1e-5 for _, _, w, _ in v), v
    r = tr._rev_kinds
    r["_"] = {"rows": m["dopt/rows_trained"], "total_tokens": m["gpk/total_tokens"], "gen_rows": m["gpk/gen_rows"]}
    rows_out.append(r)
    if it == 0:
        print("one draw:", json.dumps(r, indent=0), f"{time.time() - t0:.0f} s", flush=True)
json.dump(rows_out, open(out, "w"))
KN = ("fixed_j0", "rev_k1", "rev_kn_first", "rev_kn_later", "anchor")
tot = {f: sum(sum(r.get(k, {}).get(f, 0) for k in KN) for r in rows_out) for f in ("rows", "tokens", "pg", "kl")}
print("| kind | rows an update (mean, min to max) | response tokens | share of policy weight | share of KL weight |\n|---|---|---|---|---|")
for k in KN:
    v = [r.get(k, {}).get("rows", 0) for r in rows_out]
    f = lambda q: sum(r.get(k, {}).get(q, 0.0) for r in rows_out)          # noqa: E731
    print(f"| {k} | {np.mean(v):.0f} ({min(v)} to {max(v)}) | {f('tokens') / len(rows_out):,.0f} | {f('pg') / tot['pg']:.3f} | {f('kl') / tot['kl']:.3f} |")
v = [r["_"]["rows"] for r in rows_out]
w = [r["_"]["total_tokens"] for r in rows_out]
print(f"kept rows {np.mean(v):.0f} ({min(v)} to {max(v)}), prompt + response tokens {np.mean(w):,.0f} ({min(w):,.0f} to {max(w):,.0f})")
