"""gpk1 bridge build, final form (STAGE14_GEMINI.md "Final form of the guided replies", 12-23), phase B (vLLM env, one process
per GPU, shard i of n), frozen merged_fcr1g17. Two modes, run one after the other by the stage:

  u  (reference) per rendered state (render_gpk1f.py rows without error, not held aside): one unguided reply on the plain prompt
     P with the RL rollout sampler (T 1.0, top-p .95, top-k 20, min-p 0, presence 1.5), thinking to '</think>' or the
     state's think budget; its native likelihood = mean log-prob of its thinking tokens on P (prompt log-probs, no penalty).
     Output U_DIR/u_<i>.jsonl. The cells' median think length (item 7, the cap) and the q25 of moves and of native likelihood
     (item 5) are taken over these replies.
  g  (guided) per state: 8 candidates on the hinted prompt P_g with the same sampler in the two requests of
     dopt_rl.agent_loop._decide2: thinking capped at the cell's median unguided think length (from U_DIR, all shards), then the
     answer after P_g + thinking + CLOSE_TEXT (1024 tokens, to the end of turn). For every candidate that closed, ended its
     answer, has ACTION and PARENT lines and passes the leak rules (leakrx) on thinking and rationale:
       ref     log pi_ref(y_t | P_g) per token of y = tok(z) + tok(CLOSE_TEXT) + tok(answer) + <|im_end|> (the ids
               agent_loop._guided trains), prompt log-probs without the presence penalty (item 2)
       plain   on P + tok(z) + tok(CLOSE_TEXT): the greedy answer (T 0, 1024 tokens; item 5) and the native likelihood of the
               thinking (mean prompt log-prob of tok(z) on P)
     Output OUT_DIR/gen_<i>.jsonl, one row per state, every candidate kept with its fields; phase C decides.
Both modes resume: states already written are skipped.
usage: python bridge_gen4.py u MODEL RENDER_JSONL U_DIR SHARD NSHARDS
       python bridge_gen4.py g MODEL RENDER_JSONL U_DIR OUT_DIR SHARD NSHARDS
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vllm import LLM, SamplingParams                           # noqa: E402
from vllm.inputs import TokensPrompt                            # noqa: E402

from leakrx import leak                                          # noqa: E402

THINK_END = 248069
N_CAND = 8
ANSWER_CAP = 1024
CLOSE_TEXT = "\n</think>\n\n"
MAX_LEN = 65536
PARENT_RX = re.compile(r"PARENT:\s*#\d+")


def _rows(render, shard, nsh):
    out = []
    for i, l in enumerate(open(render, encoding="utf-8")):
        r = json.loads(l)
        if "error" in r or r.get("held_aside") or i % nsh != shard:
            continue
        out.append(r)
    return out


def _done(path):
    if not os.path.exists(path):
        return set()
    return {json.loads(l)["prefix_id"] for l in open(path, encoding="utf-8")}


def main():
    mode = sys.argv[1]
    if mode == "u":
        model, render, u_dir, shard, nsh = sys.argv[2:7]
        out_dir = u_dir
        out_path = os.path.join(u_dir, f"u_{int(shard)}.jsonl")
    else:
        model, render, u_dir, out_dir, shard, nsh = sys.argv[2:8]
        out_path = os.path.join(out_dir, f"gen_{int(shard)}.jsonl")
    shard, nsh = int(shard), int(nsh)
    os.makedirs(out_dir, exist_ok=True)
    tag = f"[gen4{mode} {shard}]"
    rows = _rows(render, shard, nsh)
    done = _done(out_path)
    rows = [r for r in rows if r["prefix_id"] not in done]
    cap = None
    if mode == "g":
        U = [json.loads(l) for f in sorted(glob.glob(os.path.join(u_dir, "u_*.jsonl"))) for l in open(f, encoding="utf-8")]
        U = [u for u in U if not u.get("skip")]
        cap = {c: int(np.median([u["think_tokens"] for u in U if u["cell"] == c])) for c in sorted({u["cell"] for u in U})}
        print(f"{tag} cell caps {cap} (from {len(U)} unguided replies)", flush=True)
        rows = [r for r in rows if r["cell"] in cap]
    lim = (lambda r: len(r["P"]) + r["think_budget"] + 64) if mode == "u" else \
          (lambda r: max(len(r["P_g"]), len(r["P"])) + cap[r["cell"]] + ANSWER_CAP + 64)
    long_ = [r for r in rows if lim(r) > MAX_LEN]
    if long_:
        with open(out_path, "a", encoding="utf-8") as f:
            for r in long_:
                f.write(json.dumps({"prefix_id": r["prefix_id"], "cell": r["cell"], "problem_id": r["problem_id"],
                                    "skip": "prompt_too_long", "prompt_len": len(r["P_g"])}) + "\n")
        rows = [r for r in rows if lim(r) <= MAX_LEN]
    t0 = time.time()
    print(f"{tag} {len(rows)} states ({len(done)} done before, {len(long_)} too long)", flush=True)
    if not rows:
        print(f"{tag} all done 0 s", flush=True)
        return
    # gpu_memory_utilization .72: the prompt log-prob passes hold full-vocabulary float32 logits of up to
    # max_num_batched_tokens positions outside the KV pool (as bridge_gen.py of the first build)
    llm = LLM(model=model, dtype="bfloat16", max_model_len=MAX_LEN, gpu_memory_utilization=0.72, enable_prefix_caching=True,
              max_num_batched_tokens=8192, max_num_seqs=256, seed=5321 + shard + (100 if mode == "g" else 0),
              limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()
    close_ids = [int(x) for x in tok.encode(CLOSE_TEXT, add_special_tokens=False)]
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))
    eos = sorted({int(x) for x in (im_end, tok.eos_token_id) if x is not None})
    enc = lambda s: [int(x) for x in tok.encode(s, add_special_tokens=False)]     # noqa: E731

    def sp(n, max_tokens, stops):
        return SamplingParams(n=n, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5,
                              repetition_penalty=1.0, max_tokens=max_tokens, stop_token_ids=stops)

    def gen(prompts, params):
        if not prompts:
            return []
        return llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], params, use_tqdm=False)

    def think_of(c):
        ids = list(c.token_ids)
        closed = bool(ids) and ids[-1] == THINK_END
        if closed or (ids and ids[-1] in eos):
            ids = ids[:-1]
        return ids, closed

    def prompt_lp(seqs, starts, lens, greedy=False):
        """mean / per-token prompt log-probs of seq[s:s+n] (lp of token t given seq[:t]); with greedy, also the greedy
        continuation of each seq."""
        params = (SamplingParams(n=1, temperature=0.0, max_tokens=ANSWER_CAP, stop_token_ids=eos, prompt_logprobs=0)
                  if greedy else SamplingParams(n=1, temperature=1.0, max_tokens=1, prompt_logprobs=0))
        res = []
        if not seqs:
            return res
        for seq, s, n, o in zip(seqs, starts, lens, gen(seqs, params)):
            pl = o.prompt_logprobs
            lp = [float(pl[t][seq[t]].logprob) for t in range(s, s + n)]
            txt = None
            if greedy:
                ids = list(o.outputs[0].token_ids)
                if ids and ids[-1] in eos:
                    ids = ids[:-1]
                txt = tok.decode(ids, skip_special_tokens=False)
            res.append((lp, txt))
        return res

    def chunk_u(rows):
        by_b = {}
        for k, r in enumerate(rows):
            by_b.setdefault(int(r["think_budget"]), []).append(k)
        Z = [None] * len(rows)
        for b, idx in sorted(by_b.items()):
            for k, o in zip(idx, gen([rows[k]["P"] for k in idx], sp(1, b, [THINK_END] + eos))):
                Z[k] = think_of(o.outputs[0])
        print(f"{tag} thinking done {time.time() - t0:.0f} s", flush=True)
        zt = [enc(tok.decode(ids, skip_special_tokens=False)) for ids, _c in Z]
        nat = prompt_lp([r["P"] + z for r, z in zip(rows, zt)], [len(r["P"]) for r in rows], [len(z) for z in zt])
        with open(out_path, "a", encoding="utf-8") as f:
            for r, (ids, closed), z, (lp, _t) in zip(rows, Z, zt, nat):
                f.write(json.dumps({"prefix_id": r["prefix_id"], "cell": r["cell"], "problem_id": r["problem_id"],
                                    "z": tok.decode(ids, skip_special_tokens=False), "think_tokens": len(ids),
                                    "closed": closed, "native": float(np.mean(lp)) if lp else None}) + "\n")
        print(f"{tag} chunk {len(rows)} states {time.time() - t0:.0f} s", flush=True)

    def chunk_g(rows):
        T = [None] * len(rows)
        for c in sorted(cap):
            idx = [k for k, r in enumerate(rows) if r["cell"] == c]
            if idx:
                for k, o in zip(idx, gen([rows[k]["P_g"] for k in idx], sp(N_CAND, cap[c], [THINK_END] + eos))):
                    T[k] = o.outputs
        print(f"{tag} thinking done {time.time() - t0:.0f} s", flush=True)
        cands, jobs = [], []
        for k, outs in enumerate(T):
            cs = []
            for c in outs:
                ids, closed = think_of(c)
                cs.append({"z": tok.decode(ids, skip_special_tokens=False), "think_tokens": len(ids), "closed": closed,
                           "finish": c.finish_reason})
                if closed:
                    jobs.append((k, len(cs) - 1, rows[k]["P_g"] + ids + close_ids))
            cands.append(cs)
        for (k, ci, _p), o in zip(jobs, gen([j[2] for j in jobs], sp(1, ANSWER_CAP, eos))):
            ids = list(o.outputs[0].token_ids)
            ended = bool(ids) and ids[-1] in eos
            if ended:
                ids = ids[:-1]
            cands[k][ci].update(answer=tok.decode(ids, skip_special_tokens=False), answer_tokens=len(ids), answer_ended=ended)
        print(f"{tag} answers done {time.time() - t0:.0f} s", flush=True)
        pre = []
        for k, cs in enumerate(cands):
            for ci, c in enumerate(cs):
                a = c.get("answer") or ""
                rat = a.split("ACTION:")[0]
                ok = (c["closed"] and c.get("answer_ended") and "ACTION:" in a and PARENT_RX.search(a) is not None
                      and not leak(c["z"]) and not leak(rat))
                c["pre"] = bool(ok)
                if ok:
                    pre.append((k, ci))
        y = []
        for k, ci in pre:
            c = cands[k][ci]
            zt = enc(c["z"])
            y.append((zt, zt + close_ids + enc(c["answer"]) + [im_end]))
        ref = prompt_lp([rows[k]["P_g"] + yy for (k, _ci), (_zt, yy) in zip(pre, y)],
                        [len(rows[k]["P_g"]) for k, _ci in pre], [len(yy) for _zt, yy in y])
        print(f"{tag} ref log-probs done {time.time() - t0:.0f} s", flush=True)
        pl = prompt_lp([rows[k]["P"] + zt + close_ids for (k, _ci), (zt, _yy) in zip(pre, y)],
                       [len(rows[k]["P"]) for k, _ci in pre], [len(zt) for zt, _yy in y], greedy=True)
        print(f"{tag} plain greedy / native done {time.time() - t0:.0f} s", flush=True)
        for (k, ci), (zt, yy), (rl, _t), (nl, gtxt) in zip(pre, y, ref, pl):
            cands[k][ci].update(ref_lp=[round(x, 5) for x in rl], y_len=len(yy), z_len=len(zt),
                                native=float(np.mean(nl)) if nl else None, greedy_answer=gtxt)
        with open(out_path, "a", encoding="utf-8") as f:
            for r, cs in zip(rows, cands):
                f.write(json.dumps({"prefix_id": r["prefix_id"], "cell": r["cell"], "problem_id": r["problem_id"],
                                    "a_star": r["a_star"], "a_parent": r["a_parent"], "a_action": r["a_action"],
                                    "verb": r["verb"], "hint": r["hint"], "R_T": r["R_T"], "cap": cap[r["cell"]],
                                    "cands": cs}) + "\n")
        print(f"{tag} chunk {len(rows)} states {time.time() - t0:.0f} s", flush=True)

    CH = 96
    for c0 in range(0, len(rows), CH):
        (chunk_u if mode == "u" else chunk_g)(rows[c0:c0 + CH])
    print(f"{tag} all done {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
