"""gpk1 bridge build v3, phase B (vLLM env, one process per GPU, shard i of n): guided replies of frozen merged_fcr1g17 in the
form of STAGE14_GEMINI.md "Coordinator's change to the guided replies" (12-23 08:10).
Per rendered state (render_gpk1h.py rows without error and not held aside):
  8 candidates on P_g (the prompt with the value-free hint), with the RL rollout sampler of pkb1 / fcr1 (T 1.0, top-p .95,
  top-k 20, min-p 0, presence penalty 1.5) in the two requests of dopt_rl.agent_loop._decide2:
    1. thinking to '</think>', at most the family's median unguided think length (quartiles_fcr1g17.json); a candidate not
       closed by then is kept in the file as closed = false (phase C drops it);
    2. for a closed thinking, the answer after P_g + thinking + CLOSE_TEXT, at most 1024 tokens, to the end of turn.
  The reply is stored whole (thinking text and answer text as generated); nothing is attached or replaced.
Output: OUT/gen_<i>.jsonl, one row per state (resumable: states already written are skipped).
usage: python bridge_gen3.py MODEL RENDER_JSONL QUARTILES_JSON OUT_DIR SHARD NSHARDS
"""
from __future__ import annotations

import json
import os
import sys
import time

from vllm import LLM, SamplingParams                           # noqa: E402
from vllm.inputs import TokensPrompt                            # noqa: E402

THINK_END = 248069
N_CAND = 8
ANSWER_CAP = 1024
CLOSE_TEXT = "\n</think>\n\n"
MAX_LEN = 65536


def main():
    model, render, qfile, out_dir, shard, nsh = sys.argv[1:7]
    shard, nsh = int(shard), int(nsh)
    os.makedirs(out_dir, exist_ok=True)
    Q = json.load(open(qfile))["families"]
    cap = {f: int(Q[f]["quartiles"]["tok"]["median"]) for f in Q}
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
    fit = max(cap.values()) + ANSWER_CAP + 64
    long_ = [r for r in rows if len(r["P_g"]) + fit > MAX_LEN]
    if long_:
        with open(out_path, "a", encoding="utf-8") as f:
            for r in long_:
                f.write(json.dumps({"prefix_id": r["prefix_id"], "cell": r["cell"], "problem_id": r["problem_id"],
                                    "skip": "prompt_too_long", "prompt_len": len(r["P_g"])}) + "\n")
        rows = [r for r in rows if len(r["P_g"]) + fit <= MAX_LEN]
    t0 = time.time()
    print(f"[gen3 {shard}] {len(rows)} states ({len(done)} done before, {len(long_)} too long)", flush=True)
    if not rows:
        print(f"[gen3 {shard}] all done 0 s", flush=True)
        return
    llm = LLM(model=model, dtype="bfloat16", max_model_len=MAX_LEN, gpu_memory_utilization=0.85, enable_prefix_caching=True,
              max_num_batched_tokens=8192, max_num_seqs=256, seed=4321 + shard,
              limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()
    close_ids = tok.encode(CLOSE_TEXT, add_special_tokens=False)
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    eos = sorted({int(x) for x in eos if x is not None})

    def sp(n, max_tokens, stops):
        return SamplingParams(n=n, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5,
                              repetition_penalty=1.0, max_tokens=max_tokens, stop_token_ids=stops)

    def run_chunk(rows):
        # 1. thinking, 8 per state, capped at the family median
        T = [None] * len(rows)
        for fam in sorted(cap):
            idx = [k for k, r in enumerate(rows) if r["cell"].startswith(fam + "|")]
            if not idx:
                continue
            outs = llm.generate([TokensPrompt(prompt_token_ids=rows[k]["P_g"]) for k in idx],
                                sp(N_CAND, cap[fam], [THINK_END] + eos), use_tqdm=False)
            for k, o in zip(idx, outs):
                T[k] = o.outputs
        print(f"[gen3 {shard}] thinking done {time.time() - t0:.0f} s", flush=True)
        # 2. answers after each closed thinking
        cands, jobs = [], []
        for k, outs in enumerate(T):
            cs = []
            for c in outs:
                ids = list(c.token_ids)
                closed = bool(ids) and ids[-1] == THINK_END
                if closed or (ids and ids[-1] in eos):
                    ids = ids[:-1]
                z = tok.decode(ids, skip_special_tokens=False)
                cs.append({"z": z, "think_tokens": len(ids), "closed": closed, "finish": c.finish_reason})
                if closed:
                    jobs.append((k, len(cs) - 1, rows[k]["P_g"] + ids + close_ids))
            cands.append(cs)
        if jobs:
            outs = llm.generate([TokensPrompt(prompt_token_ids=j[2]) for j in jobs], sp(1, ANSWER_CAP, eos), use_tqdm=False)
            for (k, ci, _p), o in zip(jobs, outs):
                a = o.outputs[0]
                ids = list(a.token_ids)
                ended = bool(ids) and ids[-1] in eos
                if ended:
                    ids = ids[:-1]
                cands[k][ci].update(answer=tok.decode(ids, skip_special_tokens=False), answer_tokens=len(ids),
                                    answer_ended=ended)
        print(f"[gen3 {shard}] answers done {time.time() - t0:.0f} s", flush=True)
        with open(out_path, "a", encoding="utf-8") as f:
            for r, cs in zip(rows, cands):
                f.write(json.dumps({"prefix_id": r["prefix_id"], "cell": r["cell"], "problem_id": r["problem_id"],
                                    "a_star": r["a_star"], "a_parent": r["a_parent"], "a_action": r["a_action"],
                                    "verb": r["verb"], "hint": r["hint"], "R_T": r["R_T"], "cands": cs}) + "\n")
        print(f"[gen3 {shard}] chunk {len(rows)} states {time.time() - t0:.0f} s", flush=True)

    CH = 96
    for c0 in range(0, len(rows), CH):
        run_chunk(rows[c0:c0 + CH])
    print(f"[gen3 {shard}] all done {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
