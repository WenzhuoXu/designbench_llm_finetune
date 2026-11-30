"""api1 S0b: does the turn advantage have a direction shared across states, at base weights?

    python -m llm_finetune.rl_dataxp.api1_s0b sample --config CFG --states S.jsonl --sigma G.jsonl --per-family 48 \\
        --servers URL ... --model base --run-dir RUN [--workers 64]
        per family the first --per-family usable states of the pool's stable order (turn_grpo.load_pool: sigma known,
        rebuild matched, long grid2op left out), states.group_size one-turn samples each with the training sampling
        (config rollout.*), token ids kept -> RUN/rollouts/raw.jsonl, and RUN/rollouts/step_00000.jsonl with each
        record's calls = its replies' (prompt ids, completion ids, forced) as grad_probe.py reads them.
    python -m llm_finetune.rl_dataxp.api1_s0b rho --run-dir RUN --sketches DIR [--k-cost 0.1] [--norm clip|unit|raw]
        grad_probe.py --fresh output (one sketch per reply: rationale .r and the part after </think> .a, the forced
        close excluded). Per state u: G_u = sum over its samples i of A_i * sum over i's replies of g_reply, A_i = r_i -
        mean r of u, r = V - k_cost k. rho = mean over pairs u != v of <G_u, G_v> / mean over u of |G_u|^2, over pairs
        of the same family and of different families, delete-one-state jackknife se; the same for the positive
        control (log-prob per token, centred in the state) and for V alone. Reply gradients clipped to 3x the median
        norm (clip), scaled to norm 1 (unit), or as stored (raw).

Simulator env for sample (no torch); numpy for rho.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys


def cmd_sample(a) -> int:
    from . import rollout, turn_grpo as TG
    cfg = TG.load_config(a.config, a.overrides)
    pool = TG.load_pool([a.states], list(a.sigma), cfg["states"]["families"], True)
    states = []
    for f in sorted(pool):
        states += pool[f][:a.per_family]
    print("S0b: %d states %s" % (len(states), {f: min(len(v), a.per_family) for f, v in sorted(pool.items())}), flush=True)
    os.makedirs(os.path.join(a.run_dir, "rollouts"), exist_ok=True)
    eps = TG.turn_episodes(states, cfg, 0, len(a.servers), tag="p")
    if a.keep_shards:                   # S0s: state j goes to shard j % state_shards; groups and seeds as in the full set
        keep = {int(x) for x in a.keep_shards.split(",")}
        eps = [e for e in eps if int(e["group"].split("/")[1]) % a.state_shards in keep]
        for i, e in enumerate(eps):
            e["server"] = i // int(cfg["states"]["group_size"]) % max(1, len(a.servers))
        print("S0s: state shards %s of %d: %d episodes" % (sorted(keep), a.state_shards, len(eps)), flush=True)
    r = cfg["rollout"]
    req = {"script": cfg["harness"]["script"],
           "harness_argv": TG.harness_argv(cfg, 20, r["top_p"], r["top_k"], True) + list(a.harness_arg or []),
           "servers": a.servers, "model": a.model, "policy_label": "s0b_" + a.model, "temperature": r["temperature"],
           "turns": 20, "inject": {}, "require_token_ids": False, "workers": a.workers, "env": {}, "episodes": eps,
           "disk_full_wait_min": 120}
    raw = os.path.join(a.run_dir, "rollouts", "raw.jsonl")
    with open(raw + ".request.json", "w") as fo:
        json.dump(req, fo)
    rc = rollout.cmd_run(argparse.Namespace(request=raw + ".request.json", out=raw))
    n = 0
    with open(os.path.join(a.run_dir, "rollouts", "step_00000.jsonl.tmp"), "w") as fo:
        for line in open(raw):
            rec = json.loads(line)
            turns = rec["episode"].get("turns") or []
            rec["calls"] = [{"prompt_token_ids": x.get("prompt_token_ids"), "token_ids": x.get("token_ids"),
                             "forced": x.get("forced")} for x in (turns[0].get("replies") if turns else [])]
            fo.write(json.dumps(rec) + "\n")
            n += 1
    os.replace(os.path.join(a.run_dir, "rollouts", "step_00000.jsonl.tmp"),
               os.path.join(a.run_dir, "rollouts", "step_00000.jsonl"))
    _, st = TG.build_samples([json.loads(l) for l in open(raw)], 0.1)
    print("S0b samples: %d records; %s" % (n, json.dumps(st)), flush=True)
    return rc


def rho_stats(Gs, fam, which):
    """(rho, jackknife se, pairs) over pairs of states of the same family (which='same'), different families
    ('cross') or all pairs ('all')."""
    import numpy as np
    K = Gs @ Gs.T
    n = K.shape[0]
    f = np.array(fam)
    same = f[:, None] == f[None, :]
    off = ~np.eye(n, dtype=bool)
    M = off & (same if which == "same" else (~same if which == "cross" else np.ones_like(same)))

    def rho(idx):
        sub = M[np.ix_(idx, idx)]
        k = K[np.ix_(idx, idx)]
        if sub.sum() == 0:
            return float("nan")
        return float((k * sub).sum() / sub.sum() / np.mean(np.diag(k)))

    allidx = np.arange(n)
    r = rho(allidx)
    jk = np.array([rho(np.delete(allidx, i)) for i in range(n)])
    jk = jk[np.isfinite(jk)]
    se = float(np.sqrt((len(jk) - 1) / len(jk) * ((jk - jk.mean()) ** 2).sum())) if len(jk) > 1 else float("nan")
    return r, se, int(M.sum() // 2)


def cmd_rho(a) -> int:
    import numpy as np
    recs = {}
    for line in open(os.path.join(a.run_dir, "rollouts", "raw.jsonl")):
        rec = json.loads(line)
        recs[rec["key"]] = rec
    rows, sk_r, sk_a = [], [], []
    for mp in sorted(glob.glob(os.path.join(a.sketches, "s00000_k*.meta.jsonl"))):
        base = mp[:-len(".meta.jsonl")]
        meta = [json.loads(l) for l in open(mp)]
        R = np.load(base + ".r.npy")
        A_ = np.load(base + ".a.npy") if os.path.exists(base + ".a.npy") else np.zeros_like(R)
        for i, m in enumerate(meta):
            if m.get("error"):
                continue
            rows.append(m)
            sk_r.append(R[i])
            sk_a.append(A_[i])
    g = np.asarray(sk_r, dtype=np.float64) + np.asarray(sk_a, dtype=np.float64)
    norms = np.linalg.norm(g, axis=1)
    if a.norm == "clip":
        cap = 3 * np.median(norms[norms > 0])
        g = g * np.minimum(1.0, cap / np.maximum(norms, 1e-30))[:, None]
    elif a.norm == "unit":
        g = g / np.maximum(norms, 1e-30)[:, None]
    # per sample: r, V, log-prob per token
    by_state = collections.defaultdict(list)          # group -> [(row index, key)]
    for j, m in enumerate(rows):
        by_state[m["group"]].append(j)
    labels = {}
    for key, rec in recs.items():
        t = (rec["episode"].get("turns") or [None])[0]
        if rec["episode"].get("crashed") or t is None or t.get("V") is None:
            continue
        labels[key] = {"r": float(t["V"]) - a.k_cost * float(t.get("charged") or 0), "V": float(t["V"])}
    lp = collections.defaultdict(lambda: [0.0, 0])
    for m in rows:
        lp[m["key"]][0] += float(m.get("lp_r", 0)) + float(m.get("lp_a", 0))
        lp[m["key"]][1] += int(m.get("n_r", 0)) + int(m.get("n_a", 0))
    out = {}
    for lab in ("r", "V", "logp"):
        Gs, fam = [], []
        for grp, idx in sorted(by_state.items()):
            keys = sorted({rows[j]["key"] for j in idx if rows[j]["key"] in labels})
            if len(keys) < 2:
                continue
            if lab == "logp":
                val = {k: lp[k][0] / max(1, lp[k][1]) for k in keys}
            else:
                val = {k: labels[k][lab] for k in keys}
            mu = sum(val.values()) / len(val)
            G = np.zeros(g.shape[1])
            for j in idx:
                k = rows[j]["key"]
                if k in val:
                    G += (val[k] - mu) * g[j]
            if not np.any(G):
                continue
            Gs.append(G)
            fam.append(rows[idx[0]]["variant"])
        Gs = np.asarray(Gs)
        res = {"states": len(Gs)}
        for which in ("same", "cross", "all"):
            r, se, n = rho_stats(Gs, fam, which)
            res[which] = {"rho": r, "se": se, "pairs": n}
        out[lab] = res
        print("%-5s states %4d | same-family rho %+.4f (se %.4f, %d pairs) | cross-family %+.4f (se %.4f, %d pairs) | "
              "all %+.4f (se %.4f)" % (lab, len(Gs), res["same"]["rho"], res["same"]["se"], res["same"]["pairs"],
                                      res["cross"]["rho"], res["cross"]["se"], res["cross"]["pairs"],
                                      res["all"]["rho"], res["all"]["se"]), flush=True)
    fams = collections.Counter(m["variant"] for m in rows)
    print("replies %d (per family %s), norm %s, k_cost %s" % (len(rows), dict(sorted(fams.items())), a.norm, a.k_cost))
    with open(os.path.join(a.sketches, "rho_%s.json" % a.norm), "w") as fo:
        json.dump(out, fo, indent=1)
    print("S0B_RHO_DONE")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--config", required=True)
    s.add_argument("--states", required=True)
    s.add_argument("--sigma", nargs="+", required=True, help="sigma files; a later file's row for a state wins")
    s.add_argument("--per-family", type=int, default=48)
    s.add_argument("--servers", nargs="+", required=True)
    s.add_argument("--model", default="base")
    s.add_argument("--workers", type=int, default=64)
    s.add_argument("--run-dir", required=True)
    s.add_argument("--state-shards", type=int, default=1, help="S0s: cut the states (in the full set's order) into "
                   "this many shards, state j in shard j %% N")
    s.add_argument("--keep-shards", default="", help="S0s: comma-separated shards to sample here (default: all)")
    s.add_argument("--harness-arg", action="append", help="S0s: one more harness argument (repeatable), e.g. "
                   "--harness-arg=--reasoning-effort --harness-arg=low")
    s.add_argument("overrides", nargs="*")
    r = sub.add_parser("rho")
    r.add_argument("--run-dir", required=True)
    r.add_argument("--sketches", required=True)
    r.add_argument("--k-cost", type=float, default=0.1)
    r.add_argument("--norm", default="clip", choices=("clip", "unit", "raw"))
    a = ap.parse_args(argv)
    return cmd_sample(a) if a.cmd == "sample" else cmd_rho(a)


if __name__ == "__main__":
    sys.exit(main())
