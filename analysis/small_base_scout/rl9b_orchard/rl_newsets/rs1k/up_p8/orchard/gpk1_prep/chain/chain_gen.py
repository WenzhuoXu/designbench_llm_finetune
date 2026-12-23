"""chain_gen.py MODEL CHAINS_JSONL BRIDGE_REPORT OUT_DIR SHARD NSHARDS (vLLM env, one process per GPU, frozen merged_fcr1g17).

Builds the 9B-written T4|improve chains (STAGE14_T4I_GEMINI.md 1.2, coordinator's gate). All chains of the shard advance together,
one step of their 27B chain per round:
  1  prompts of every open branch (chain_env.py prompt: P as the live harness renders it, P_g with the hint)
  2  8 candidates per branch on P_g: the RL sampler (T 1.0, top-p .95, top-k 20, presence 1.5), thinking capped at the
     T4|improve cell's median unguided length, then the answer (bridge_gen4.py mode g)
  3  the standing filters on the plain prompt P, in bridge_select4.py's order and with its reference values: closed, parse, leak
     (plus the chain hint's own wording), moves >= q25, native >= q25, the greedy answer after the reply's thinking names its
     own PARENT and verb set; log pi_ref(y | P_g) per token without the presence penalty
  4  the environment (chain_env.py step): refused, revisit and diverged replies drop; the others carry class, finish value and
     the window's G, D up to this turn
  5  ranking over the branches of one chain (rank): class match first, then finish value (lowest violation when infeasible),
     then plain likelihood; a reply that stays in a class of the start tree drops when the 27B's edit changed class. The two
     best replies of distinct classes advance.
Class match of a step = the exact class key of the 27B's design, or the same sheets and rotations with every part and pad in the
27B's quarter of its board cell (the hint carries no coordinate, so the exact key is out of reach once a part has moved).
Chains whose build from s_0 leaves no trajectory with G > 0 and D = 0 are built again from the 27B's own later states of the
chain (k = 1 .. L-1, >= 4 calls left).
Output OUT_DIR/chain_<shard>.json {turns: {tid: reply record}, runs: [{root, k0, start, paths: [[tid, ...], ...]}]}: every clean
reply that passed the ranking rule is the end of one path; chain_pool.py picks the trajectories. A round is saved when it ends
(OUT_DIR/round_<shard>.json) and a restart continues with the next one.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vllm import LLM, SamplingParams                           # noqa: E402
from vllm.inputs import TokensPrompt                            # noqa: E402

from leakrx import leak_chain                                    # noqa: E402

THINK_END, N_CAND, ANSWER_CAP, MAX_LEN, BEAM = 248069, 8, 1024, 65536, 2
CLOSE_TEXT = "\n</think>\n\n"
VERB = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(")
MOVE = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(([^()\n]{0,160})\)")
PAR = re.compile(r"PARENT:[ \t]*#(\d+)")


def parse_answer(answer):
    """dopt.parse.parse_answer (format v2): (rationale, action text, parent) or None."""
    lines = (answer or "").strip().split("\n")
    a = [i for i, l in enumerate(lines) if l.strip().startswith("ACTION:")]
    p = [i for i, l in enumerate(lines) if l.strip().startswith("PARENT:")]
    if len(a) != 1 or len(p) != 1 or p[0] < a[0]:
        return None
    act, rat = lines[a[0]].strip()[len("ACTION:"):].strip(), "\n".join(lines[:a[0]]).strip()
    m = PAR.fullmatch(lines[p[0]].strip())
    if not act or not rat or not m or any(l.strip() for l in lines[a[0] + 1:p[0]] + lines[p[0] + 1:]):
        return None
    return rat, act, int(m.group(1))


verbs = lambda t: frozenset(v for v in VERB.findall(t or "") if v != "BUNDLE")                  # noqa: E731
moves = lambda t: len({re.sub(r"\s+", "", v + "(" + a + ")") for v, a in MOVE.findall(t or "")})   # noqa: E731


class Helper:
    def __init__(self):
        self.p = subprocess.Popen(["bash", os.environ["CHAIN_HELPER"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, encoding="utf-8", bufsize=1)

    def __call__(self, op, jobs):
        if not jobs:
            return []
        self.p.stdin.write(json.dumps({"op": op, "jobs": jobs}) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("chain_env.py exited")
        res = json.loads(line)
        for r in res:
            if isinstance(r, dict) and "error" in r:
                print(f"[helper {op}] {r['error'][-400:]}", flush=True)
        return res


def main():
    model, chains_f, rep_f, out = sys.argv[1:5]
    shard, nsh = int(sys.argv[5]), int(sys.argv[6])
    tag = f"[chain {shard}]"
    st_dir = os.path.join(out, "states")
    os.makedirs(st_dir, exist_ok=True)
    fin_f, rnd_f = os.path.join(out, f"chain_{shard}.json"), os.path.join(out, f"round_{shard}.json")
    if os.path.exists(fin_f):
        print(f"{tag} all done (before)", flush=True)
        return
    q = json.load(open(rep_f))["unguided_reference"]["T4|improve"]
    cap, m25, n25 = int(q["think_median"]), float(q["moves_q25"]), float(q["native_q25"])
    CH = {c["prefix_id"]: c for i, c in enumerate(json.loads(l) for l in open(chains_f, encoding="utf-8")) if i % nsh == shard}
    env = Helper()
    t0 = time.time()
    print(f"{tag} {len(CH)} chains, think cap {cap}, moves q25 {m25}, native q25 {n25:.4f}", flush=True)

    if os.path.exists(rnd_f):
        S = json.load(open(rnd_f))
        print(f"{tag} resuming after {S['phase']} round {S['round']}", flush=True)
    else:
        ids = sorted(CH)
        tg = env("target", [{"log": CH[p]["log"], "upto": CH[p]["upto"], "steps": CH[p]["steps"]} for p in ids])
        so = env("start", [{"log": CH[p]["log"], "upto": CH[p]["upto"]} for p in ids])
        S = {"phase": "root", "round": 0, "turns": {}, "runs": {}, "target": dict(zip(ids, tg)), "stat": {}, "n": 0}
        for p, s in zip(ids, so):
            if "error" in s or isinstance(S["target"][p], dict):
                continue
            c = CH[p]
            S["runs"][f"{p}@0"] = {"root": p, "k0": 0, "paths": [], "start": {**s, "sv": c["sv"], "log": c["log"], "upto": c["upto"]},
                                   "open": [{"log": c["log"], "upto": c["upto"], "j": 0, "id_map": {}, "tids": [], "n0": s["n0"],
                                             "inc0": s["inc0"], "sv": c["sv"]}]}

    llm = LLM(model=model, dtype="bfloat16", max_model_len=MAX_LEN, gpu_memory_utilization=0.72, enable_prefix_caching=True,
              max_num_batched_tokens=8192, max_num_seqs=256, seed=7321 + shard + 10 * S["n"],
              limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()
    close_ids = [int(x) for x in tok.encode(CLOSE_TEXT, add_special_tokens=False)]
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))
    eos = sorted({int(x) for x in (im_end, tok.eos_token_id) if x is not None})
    enc = lambda s: [int(x) for x in tok.encode(s, add_special_tokens=False)]     # noqa: E731
    sp = lambda n, mx, stops: SamplingParams(n=n, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5,   # noqa: E731
                                             repetition_penalty=1.0, max_tokens=mx, stop_token_ids=stops)

    def gen(prompts, params):
        return llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], params, use_tqdm=False) if prompts else []

    def prompt_lp(seqs, starts, lens, greedy=False):
        params = (SamplingParams(n=1, temperature=0.0, max_tokens=ANSWER_CAP, stop_token_ids=eos, prompt_logprobs=0)
                  if greedy else SamplingParams(n=1, temperature=1.0, max_tokens=1, prompt_logprobs=0))
        res = []
        for seq, s, n, o in zip(seqs, starts, lens, gen(seqs, params)):
            lp = [float(o.prompt_logprobs[t][seq[t]].logprob) for t in range(s, s + n)]
            txt = None
            if greedy:
                ids = list(o.outputs[0].token_ids)
                txt = tok.decode(ids[:-1] if ids and ids[-1] in eos else ids, skip_special_tokens=False)
            res.append((lp, txt))
        return res

    def propose(rows, stat):
        """rows: prompt records; per row the replies that pass the plain-prompt filters."""
        add = lambda k, n=1: stat.__setitem__(k, stat.get(k, 0) + n)                             # noqa: E731
        good = [[] for _ in rows]
        T = gen([r["P_g"] for r in rows], sp(N_CAND, cap, [THINK_END] + eos))
        jobs = []
        for k, o in enumerate(T):
            for c in o.outputs:
                ids = list(c.token_ids)
                add("candidates")
                if ids and ids[-1] == THINK_END:
                    add("closed")
                    jobs.append((k, ids[:-1], rows[k]["P_g"] + ids[:-1] + close_ids))
        pre = []
        for (k, zi, _p), o in zip(jobs, gen([j[2] for j in jobs], sp(1, ANSWER_CAP, eos))):
            ids = list(o.outputs[0].token_ids)
            if not ids or ids[-1] not in eos:
                continue
            z, ans = tok.decode(zi, skip_special_tokens=False), tok.decode(ids[:-1], skip_special_tokens=False)
            pa = parse_answer(ans)
            if pa is None:
                continue
            add("parse")
            if leak_chain(z) or leak_chain(pa[0]):
                continue
            add("leak")
            if moves(z) < m25:
                continue
            add("moves")
            zt = enc(z)
            pre.append({"k": k, "z": z, "answer": ans, "action": pa[1], "parent": pa[2], "zt": zt, "z_len": len(zt),
                        "y": zt + close_ids + enc(ans) + [im_end]})
        pl = prompt_lp([rows[c["k"]]["P"] + c["zt"] + close_ids for c in pre], [len(rows[c["k"]]["P"]) for c in pre],
                       [c["z_len"] for c in pre], greedy=True)
        kept = []
        for c, (nl, g) in zip(pre, pl):
            c["native"] = float(np.mean(nl)) if nl else None
            if c["native"] is None or c["native"] < n25:
                continue
            add("native")
            gp = parse_answer(g)
            if gp is None or gp[2] != c["parent"] or verbs(gp[1]) != verbs(c["action"]):
                continue
            add("greedy")
            kept.append(c)
        ref = prompt_lp([rows[c["k"]]["P_g"] + c["y"] for c in kept], [len(rows[c["k"]]["P_g"]) for c in kept],
                        [len(c["y"]) for c in kept])
        for c, (rl, _t) in zip(kept, ref):
            c["ref_lp"], c["y_len"] = [round(x, 5) for x in rl], len(c["y"])
            c.pop("zt")
            good[c.pop("k")].append(c)
        return good

    def save(path, obj):
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(obj, f)
        os.replace(path + ".tmp", path)

    while True:
        open_ = [(rk, b) for rk, r in S["runs"].items() for b in r["open"]]
        if not open_:
            if S["phase"] == "fallback":
                break
            # gate amendment 3: the 27B's own later states where s_0 gave nothing
            S["phase"], S["round"] = "fallback", 0
            jobs = []
            for r in list(S["runs"].values()):
                c = CH[r["root"]]
                if any(S["turns"][t[-1]]["env"]["G"] > 0 and abs(S["turns"][t[-1]]["env"]["D"]) <= 1e-12 for t in r["paths"]):
                    continue
                jobs += [(r["root"], k, {"log": c["branch_log"], "upto": int(c["steps"][k - 1]["decision"]) + 1}) for k in range(1, c["L"])]
            n_no = len({p for p, _k, _q in jobs})
            for (p, k, q_), s in zip(jobs, env("start", [x[2] for x in jobs])):
                if "error" in s or s["remaining"] < 4:
                    continue
                S["runs"][f"{p}@{k}"] = {"root": p, "k0": k, "paths": [], "start": {**s, **q_},
                                         "open": [{**q_, "j": k, "id_map": {}, "tids": [], "n0": s["n0"], "inc0": s["inc0"], "sv": s["sv"]}]}
            print(f"{tag} fallback: {n_no} chains, {sum(1 for r in S['runs'].values() if r['k0'])} starts {time.time() - t0:.0f} s", flush=True)
            save(rnd_f, S)
            continue
        S["n"] += 1
        S["round"] += 1
        pr = env("prompt", [{"chain": {k: CH[S["runs"][rk]["root"]][k] for k in ("L", "steps")}, "st": b} for rk, b in open_])
        rows = []
        for (rk, b), p in zip(open_, pr):
            if p.get("P") is None or max(len(p["P"]), len(p["P_g"])) + cap + ANSWER_CAP + 64 > MAX_LEN:
                continue
            rows.append({**p, "rk": rk, "b": b})
        stat = S["stat"].setdefault(f"{S['phase']} round {S['round']}", {"branches": len(open_), "prompts": len(rows)})
        for r in S["runs"].values():
            r["open"] = []
        found = {}
        for a in range(0, len(rows), 96):
            part = rows[a:a + 96]
            good = propose(part, stat)
            print(f"{tag} {S['phase']} round {S['round']}: {a + len(part)}/{len(rows)} branches generated {time.time() - t0:.0f} s", flush=True)
            jobs, back = [], []
            for r, cs in zip(part, good):
                for i, c in enumerate(cs):
                    c["tid"] = f"{r['rk']}.{S['n']}.{len(found.setdefault(r['rk'], []))}"
                    found[r["rk"]].append((r, c))
                if cs:
                    b = r["b"]
                    jobs.append({"st": {k: b[k] for k in ("log", "upto", "n0", "inc0", "sv")}, "st_dir": st_dir,
                                 "cands": [{k: c[k] for k in ("tid", "z", "answer", "action", "parent", "z_len", "y_len")} for c in cs]})
                    back.append(cs)
            for cs, e in zip(back, env("step", jobs)):
                for c in cs:
                    c["env"] = e.get(c["tid"], {"refusal": "error"}) if "error" not in e else {"refusal": "error"}
        for rk, L in found.items():
            run = S["runs"][rk]
            ch, tg = CH[run["root"]], S["target"][run["root"]]
            ok = []
            for r, c in L:
                v = c["env"]
                if v["refusal"] is not None:
                    w = "ref_" + v["refusal"].split(":")[0]
                    if w == "ref_error" and w not in stat:
                        print(tag, v["refusal"][-500:], flush=True)
                    stat[w] = stat.get(w, 0) + 1
                    continue
                stat["env"] = stat.get("env", 0) + 1
                j = r["j"]
                s, t = ch["steps"][j], tg[j]
                changed = s["class"] != (ch["steps"][j - 1]["class"] if j else ch["par0_class"])
                near = v["sig"] == t["sig"] and v["places"] == t["places"]
                if v["class"] == t["class"] or near:
                    tier = 1
                elif v["sig"] == t["sig"] or not v["in_C0"]:
                    tier = 2
                else:
                    tier = 3
                if tier == 3 or (changed and v["in_C0"]) or v.get("werr") or v.get("G") is None:
                    stat["rank_out"] = stat.get("rank_out", 0) + 1
                    continue
                stat[f"tier{tier}"] = stat.get(f"tier{tier}", 0) + 1
                ok.append(((tier, not v["feasible"], v["own_value"] if v["feasible"] else v["violation"], -c["native"]), r, c, tier))
            ok.sort(key=lambda x: x[0])
            seen = set()
            for _key, r, c, tier in ok:
                v, b, j = c["env"], r["b"], r["j"]
                tids = b["tids"] + [c["tid"]]
                S["turns"][c["tid"]] = {**{k: c[k] for k in ("z", "answer", "action", "parent", "z_len", "y_len", "y", "native", "ref_lp")},
                                        "P": r["P"], "hint": r["hint"], "j": j, "tier": tier, "env": v, "moves": moves(c["z"])}
                run["paths"].append(tids)
                if j + 1 < ch["L"] and v["remaining"] > 0 and len(seen) < BEAM and v["class"] not in seen:
                    seen.add(v["class"])
                    run["open"].append({"log": v["log"], "upto": v["upto"], "j": j + 1, "tids": tids, "n0": b["n0"], "inc0": b["inc0"],
                                        "sv": b["sv"], "id_map": {**r["id_map"], str(ch["steps"][j]["id"]): v["node"]}})
        save(rnd_f, S)
        print(f"{tag} {S['phase']} round {S['round']} done {time.time() - t0:.0f} s {json.dumps(stat)}", flush=True)
    save(fin_f, {k: S[k] for k in ("turns", "runs", "target", "stat")})
    print(f"{tag} all done {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
