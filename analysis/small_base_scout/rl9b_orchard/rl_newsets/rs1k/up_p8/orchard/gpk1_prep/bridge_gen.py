"""gpk1 bridge build, phase B (vLLM env, one process per GPU, shard i of n): generation and scoring with frozen
merged_fcr1g17 (STAGE14_GEMINI.md 3.2 B with gate amendments 4 and 9).
Per rendered state (render_gpk1.py rows without error and not held aside):
  1. z_u: one unguided reply on P with the RL rollout sampler (pkb1 / fcr1: T 1.0, top-p .95, top-k 20, min-p 0,
     presence penalty 1.5, the two requests of dopt_rl.agent_loop._decide2: think to '</think>' or the think budget, then the
     answer after '</think>' or the forced close).
  2. z_g^(1..m): m = 4 guided thinks on P_g (T .8, top-p .95, presence penalty 0, the spec's bridge sampler), at most
     the family's median unguided length + 1 tokens (amendment 4: a longer text fails the length rule), kept only if closed.
  3. text measures (textmet) of every closed z_g; candidates outside the amendment-4 range of fcr1g17's unguided replies
     (length q25..median, repeats / bullets / forecast share <= q75, moves >= q25) or matching the leakage regex stop here.
  4. greedy answer (T 0, answer cap 1024) on P + z + close for every remaining z_g and for z_u; its rationale is the text
     before its 'ACTION:' line.
  5. scoring on the unmodified prompt P (prompt log-probs of frozen merged_fcr1g17, no penalty):
        s(z) = P + z + close + rationale_greedy(z) + a_star_lines
     native = mean log-prob of z's tokens; act = mean log-prob of the a_star lines' tokens.
     z_u is scored the same way (its native log-prob is the family reference for the q25 rule, its act is the lift base).
Output: OUT/gen_<i>.jsonl, one row per state: the texts, greedy answers, measures and scores; phase C decides.
usage: python bridge_gen.py MODEL RENDER_JSONL QUARTILES_JSON OUT_DIR SHARD NSHARDS
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vllm import LLM, SamplingParams                           # noqa: E402
from vllm.inputs import TokensPrompt                            # noqa: E402

import textmet as TM                                             # noqa: E402

THINK_END = 248069
M_GUIDED = 4
ANSWER_CAP = 1024
CLOSE_TEXT = "\n</think>\n\n"
MAX_LEN = 65536                                                  # engine length; a state whose prompt + think budget + answer
                                                                 # cap does not fit is written with skip = "prompt_too_long"
LEAK = re.compile(r"given action|target action|\bhint\b|instructed|\bspecified\b|verified move|as requested|I commit to|"
                  r"training note|the note|already decided|decided call|told to|was asked", re.I)


def main():
    model, render, qfile, out_dir, shard, nsh = sys.argv[1:7]
    shard, nsh = int(shard), int(nsh)
    os.makedirs(out_dir, exist_ok=True)
    Q = json.load(open(qfile))["families"]
    rows = []
    for i, l in enumerate(open(render, encoding="utf-8")):
        r = json.loads(l)
        if "error" in r or r.get("held_aside") or i % nsh != shard:
            continue
        rows.append(r)
    out_path = os.path.join(out_dir, f"gen_{shard}.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["prefix_id"] for l in open(out_path, encoding="utf-8")}
    rows = [r for r in rows if r["prefix_id"] not in done]
    fit = 8000 + ANSWER_CAP + 256                                   # think budget + answer cap + close / a_star margin
    long_ = [r for r in rows if max(len(r["P"]), len(r["P_g"])) + fit > MAX_LEN]
    if long_:
        with open(out_path, "a", encoding="utf-8") as f:
            for r in long_:
                f.write(json.dumps({"prefix_id": r["prefix_id"], "cell": r["cell"], "problem_id": r["problem_id"],
                                    "skip": "prompt_too_long", "prompt_len": len(r["P"])}) + "\n")
        rows = [r for r in rows if max(len(r["P"]), len(r["P_g"])) + fit <= MAX_LEN]
    t0 = time.time()
    print(f"[gen {shard}] {len(rows)} states ({len(done)} done before)", flush=True)
    if not rows:
        return
    # gpu_memory_utilization .72: the scoring pass (prompt_logprobs) holds full-vocabulary float32 logits of up to
    # max_num_batched_tokens positions (8,192 x 248,320 x 4 B = 8.1 GB, twice with the log-softmax) outside the KV pool
    llm = LLM(model=model, dtype="bfloat16", max_model_len=MAX_LEN, gpu_memory_utilization=0.72, enable_prefix_caching=True,
              max_num_batched_tokens=8192, max_num_seqs=128, seed=1234 + shard,
              limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()
    close_ids = tok.encode(CLOSE_TEXT, add_special_tokens=False)
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    eos = [int(x) for x in eos if x is not None]
    enc = lambda s: tok.encode(s, add_special_tokens=False)     # noqa: E731

    def gen(prompts, sp):
        return [o.outputs for o in llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp, use_tqdm=False)]

    def think_of(c, budget):
        ids = list(c.token_ids)
        closed = bool(ids) and ids[-1] == THINK_END
        if closed:
            ids = ids[:-1]
        elif ids and ids[-1] in eos:
            ids = ids[:-1]                                          # an EOS before '</think>': dropped, as dopt/llm.py
        return ids[:budget], closed

    def run_chunk(rows):
        # 1. unguided z_u (two requests, presence penalty 1.5)
        sp_t = SamplingParams(n=1, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5,
                              repetition_penalty=1.0, max_tokens=8000, stop_token_ids=[THINK_END] + eos, seed=None)
        U = gen([r["P"] for r in rows], sp_t)
        zu = [think_of(c[0], 8000) for c in U]
        sp_a = SamplingParams(n=1, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5,
                              repetition_penalty=1.0, max_tokens=ANSWER_CAP, stop_token_ids=eos)
        UA = gen([r["P"] + ids + close_ids for r, (ids, _c) in zip(rows, zu)], sp_a)
        print(f"[gen {shard}] unguided done {time.time() - t0:.0f} s", flush=True)
        # 2. guided z_g (m = 4, T .8, no penalty, at most the family median + 1 tokens)
        G = []
        for fam in ("T4", "T1pub"):
            idx = [k for k, r in enumerate(rows) if r["cell"].startswith(fam + "|")]
            if not idx:
                continue
            cap = int(Q[fam]["quartiles"]["tok"]["median"]) + 1
            sp_g = SamplingParams(n=M_GUIDED, temperature=0.8, top_p=0.95, top_k=-1, min_p=0.0, presence_penalty=0.0,
                                  repetition_penalty=1.0, max_tokens=cap, stop_token_ids=[THINK_END] + eos)
            for k, outs in zip(idx, gen([rows[k]["P_g"] for k in idx], sp_g)):
                G.append((k, outs, cap))
        G.sort(key=lambda x: x[0])
        print(f"[gen {shard}] guided done {time.time() - t0:.0f} s", flush=True)
        # 3. measures + prechecks
        recs = []
        for (k, outs, cap) in G:
            r = rows[k]
            fam = r["cell"].split("|")[0]
            q = Q[fam]["quartiles"]
            cands = []
            for c in outs:
                ids, closed = think_of(c, cap)
                z = tok.decode(ids, skip_special_tokens=False).strip("\n")
                m = TM.measures(tok, fam, z)
                why = []
                if not closed:
                    why.append("not_closed")
                if not (q["tok"]["q25"] <= m["tok"] <= q["tok"]["median"]):
                    why.append("length")
                if m["rep"] > q["rep"]["q75"]:
                    why.append("repeats")
                if m["bullets"] > q["bullets"]["q75"]:
                    why.append("bullets")
                if m["fc_share"] > q["fc_share"]["q75"]:
                    why.append("forecast")
                if m["moves"] < q["moves"]["q25"]:
                    why.append("moves")
                if LEAK.search(z):
                    why.append("leak")
                cands.append({"z": z, "m": m, "fail": why})
            zu_ids, zu_closed = zu[k]
            zu_text = tok.decode(zu_ids, skip_special_tokens=False).strip("\n")
            recs.append({"k": k, "fam": fam, "cands": cands, "zu": zu_text, "zu_closed": zu_closed,
                         "zu_answer": tok.decode(UA[k][0].token_ids, skip_special_tokens=False).replace("<|im_end|>", ""),
                         "zu_m": TM.measures(tok, fam, zu_text)})
        # 4. greedy answers after z (P + z + close), for surviving candidates and z_u
        jobs = []
        for ri, rc in enumerate(recs):
            P = rows[rc["k"]]["P"]
            jobs.append((ri, -1, P + enc(rc["zu"]) + close_ids))
            for ci, c in enumerate(rc["cands"]):
                if not c["fail"]:
                    jobs.append((ri, ci, P + enc(c["z"]) + close_ids))
        sp_gr = SamplingParams(n=1, temperature=0.0, max_tokens=ANSWER_CAP, stop_token_ids=eos)
        for (ri, ci, _p), o in zip(jobs, gen([j[2] for j in jobs], sp_gr)):
            txt = tok.decode(o[0].token_ids, skip_special_tokens=False).replace("<|im_end|>", "")
            rat = txt.split("\nACTION:")[0].strip() if "\nACTION:" in txt else txt.split("ACTION:")[0].strip()
            tgt = recs[ri] if ci < 0 else recs[ri]["cands"][ci]
            tgt["greedy_answer"], tgt["rationale"] = txt, rat
        print(f"[gen {shard}] greedy done {time.time() - t0:.0f} s", flush=True)
        # 5. scores on the unmodified P: native (z tokens) and act (a_star lines after the greedy rationale)
        sj = []
        for ri, rc in enumerate(recs):
            r = rows[rc["k"]]
            a_ids = enc("\n\n" + r["a_star"])
            for ci, z, rat in [(-1, rc["zu"], rc.get("rationale", ""))] + [
                    (ci, c["z"], c.get("rationale", "")) for ci, c in enumerate(rc["cands"]) if not c["fail"]]:
                z_ids = enc(z)
                r_ids = enc(rat) if rat else []
                seq = r["P"] + z_ids + close_ids + r_ids + a_ids
                sj.append((ri, ci, len(r["P"]), len(z_ids), len(seq) - len(a_ids), seq))
        sp_s = SamplingParams(n=1, temperature=1.0, max_tokens=1, prompt_logprobs=0)
        for (ri, ci, p0, nz, a0, seq), o in zip(sj, llm.generate([TokensPrompt(prompt_token_ids=s[5]) for s in sj], sp_s,
                                                                 use_tqdm=False)):
            pl = o.prompt_logprobs
            lp = [float(pl[t][seq[t]].logprob) for t in range(1, len(seq))]   # lp[t-1] = log p(seq[t] | seq[:t])
            native = sum(lp[p0 - 1:p0 - 1 + nz]) / max(nz, 1)
            act = sum(lp[a0 - 1:]) / max(len(seq) - a0, 1)
            tgt = recs[ri] if ci < 0 else recs[ri]["cands"][ci]
            tgt["native"], tgt["act"] = native, act
        with open(out_path, "a", encoding="utf-8") as f:
            for rc in recs:
                r = rows[rc["k"]]
                f.write(json.dumps({"prefix_id": r["prefix_id"], "cell": r["cell"], "problem_id": r["problem_id"],
                                    "a_star": r["a_star"], "a_parent": r["a_parent"], "a_action": r["a_action"],
                                    "verb": r["verb"], "R_T": r["R_T"], **{k: v for k, v in rc.items() if k != "k"}}) + "\n")
        print(f"[gen {shard}] chunk {len(recs)} states {time.time() - t0:.0f} s", flush=True)

    CH = 96
    for c0 in range(0, len(rows), CH):
        run_chunk(rows[c0:c0 + CH])
    print(f"[gen {shard}] all done {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
