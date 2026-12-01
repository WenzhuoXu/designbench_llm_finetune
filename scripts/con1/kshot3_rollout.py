"""kshot3 rollouts (GPU; offline vLLM engine with the current adapter as LoRA, max_loras 1 = the one adapter served).

    python kshot3_rollout.py --prompts prompts.jsonl --model MODEL --adapter DIR --out rollouts.jsonl --seed U
        [--n 8] [--budget 8000] [--answer-tokens 1024]

Per prompt: apply_chat_template([system, user], add_generation_prompt=True) with the template's defaults (the xhigh
reasoning line, open '<think>\\n'), as the phase-0 SIB eval served it. Sampling T 1.0, top_p 1, top_k off (vLLM's raw
log-probs then equal the sampling distribution's), n samples per prompt, vLLM's log-prob of every sampled token kept.
  1. think: up to --budget tokens, stop at '</think>' or '<|im_end|>'. think_end: 'closed' (the sample wrote '</think>'),
     'budget', 'im_end' (ended its turn inside the think).
  2. answer: continued from token ids, never retokenised text: prompt ids + the think's ids + (closed: the sampled
     '</think>' id | otherwise the forced-close ids of '\\n</think>\\n\\n', not sampled, no log-probs) -> up to
     --answer-tokens tokens, stop at '<|im_end|>'.
One line per sample: sid, sample, prompt_ids, think_ids, think_lp, think_end, close_ids (forced; [] when closed by the
sample, whose '</think>' id ends think_ids), answer_ids, answer_lp, answer_finish, text (the answer decoded, without
'<|im_end|>').
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import time


def lp_of(logprobs, ids):
    out = []
    for i, (d, t) in enumerate(zip(logprobs, ids)):
        x = d.get(t) if d else None
        if x is None:
            raise RuntimeError("no log-prob for sampled token %d (position %d)" % (t, i))
        out.append(float(x.logprob))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--budget", type=int, default=8000)
    ap.add_argument("--answer-tokens", type=int, default=1024)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--no-tp-fusion", action="store_true", help="the three O2 TP fusion passes off (see TP_PASSES_OFF)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    tok = AutoTokenizer.from_pretrained(a.model)
    P = [json.loads(l) for l in open(a.prompts, encoding="utf-8") if l.strip()]
    ids_all = render_prompts(tok, P)
    t0 = time.time()
    extra = {"compilation_config": TP_PASSES_OFF} if a.no_tp_fusion else {}
    llm = make_llm(a.model, a.tp, a.max_num_seqs, a.gpu_memory_utilization, a.eager, **extra)
    lora = LoRARequest("kshot3", 1, a.adapter)
    print("engine ready %.0f s (adapter %s)" % (time.time() - t0, a.adapter), flush=True)
    rollout(llm, lora, tok, P, ids_all, a.seed, a.n, a.budget, a.answer_tokens, a.out, t0)
    print("KSHOT3_ROLLOUT_DONE %s" % json.dumps(LAST), flush=True)
    sys.stdout.flush()
    os._exit(0)          # an engine's shutdown can hang holding the GPU (Orchard smoke 178586): leave at once


# vLLM 0.29's O2 defaults turn on these three passes for dense models at TP > 1; fuse_allreduce_rms builds FlashInfer's
# trtllm_mnnvl all-reduce by JIT, which failed on Orchard's H100s (jobs 178540 / 178571). Off: the TP > 1 compile then
# matches drc's TP 1 one.
TP_PASSES_OFF = {"pass_config": {"fuse_allreduce_rms": False, "enable_sp": False, "fuse_gemm_comms": False}}
LAST = {}


def render_prompts(tok, P):
    ids_all = []
    for p in P:
        ids = tok.apply_chat_template([{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}],
                                      tokenize=True, add_generation_prompt=True)
        ids = list(ids if isinstance(ids, list) else ids["input_ids"])
        if not tok.decode(ids[-4:]).endswith("<think>\n") or "Reasoning effort is set to xhigh" not in tok.decode(ids[:80]):
            raise SystemExit("prompt of %s is not the default xhigh / open-think layout" % p["sid"])
        ids_all.append(ids)
    return ids_all


def make_llm(model, tp, max_num_seqs, gpu_memory_utilization=0.92, enforce_eager=False, **extra):
    from vllm import LLM
    return LLM(model=model, dtype="bfloat16", max_model_len=32768, gpu_memory_utilization=gpu_memory_utilization,
               max_num_seqs=max_num_seqs, enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0},
               enable_lora=True, max_lora_rank=64, max_loras=1, tensor_parallel_size=tp, enforce_eager=enforce_eager,
               **extra)


def rollout(llm, lora, tok, P, ids_all, run_seed, n, budget, answer_tokens, out_path, t0=None):
    """The two-phase sampling of the module docstring for prompts P (ids_all rendered); writes out_path; returns the
    counters and the completion-token count."""
    from vllm import SamplingParams
    t0 = t0 or time.time()
    THINK_END = tok.convert_tokens_to_ids("</think>")
    IM_END = tok.convert_tokens_to_ids("<|im_end|>")
    CLOSE = tok.encode("\n</think>\n\n", add_special_tokens=False)

    def seed(*parts):
        return int(hashlib.sha1("|".join(str(x) for x in parts).encode()).hexdigest()[:8], 16)

    t1 = time.time()
    # one request per sample, each with its own seed (prefix caching shares the prompt's KV between them)
    reqs = [(p, ids, j) for p, ids in zip(P, ids_all) for j in range(n)]
    sp1 = [SamplingParams(n=1, temperature=1.0, top_p=1.0, top_k=0, max_tokens=budget, logprobs=0,
                          stop_token_ids=[THINK_END, IM_END], seed=seed("kshot3-think", run_seed, p["sid"], j),
                          skip_special_tokens=False) for p, ids, j in reqs]
    outs1 = llm.generate([{"prompt_token_ids": ids} for p, ids, j in reqs], sp1, lora_request=lora)
    print("think phase: %d samples in %.0f s" % (len(outs1), time.time() - t1), flush=True)
    LAST["think_s"] = round(time.time() - t1, 1)
    cont, meta = [], []
    C = collections.Counter()
    for (p, ids, j), o in zip(reqs, outs1):
        for g in o.outputs[:1]:
            tids, tlp = list(g.token_ids), lp_of(g.logprobs, list(g.token_ids))
            if g.finish_reason == "length":
                end = "budget"
            elif g.stop_reason == THINK_END or (tids and tids[-1] == THINK_END):
                end = "closed"
                if not tids or tids[-1] != THINK_END:
                    raise RuntimeError("closed by '</think>' but the id is not in vLLM's output (%s)" % p["sid"])
            else:
                end = "im_end"
                if tids and tids[-1] == IM_END:          # the turn-ending token is not continued: cut it
                    tids, tlp = tids[:-1], tlp[:-1]
            C["think " + end] += 1
            close = [] if end == "closed" else list(CLOSE)
            cont.append(ids + tids + close)
            meta.append((p, j, ids, tids, tlp, end, close))
    t2 = time.time()
    sp2 = [SamplingParams(n=1, temperature=1.0, top_p=1.0, top_k=0, max_tokens=answer_tokens, logprobs=0,
                          stop_token_ids=[IM_END], seed=seed("kshot3-answer", run_seed, m[0]["sid"], m[1]),
                          skip_special_tokens=False) for m in meta]
    outs2 = llm.generate([{"prompt_token_ids": c} for c in cont], sp2, lora_request=lora)
    print("answer phase: %d answers in %.0f s" % (len(outs2), time.time() - t2), flush=True)
    LAST["answer_s"] = round(time.time() - t2, 1)
    n_tok = 0
    with open(out_path, "w", encoding="utf-8") as fo:
        for (p, j, ids, tids, tlp, end, close), o in zip(meta, outs2):
            g = o.outputs[0]
            aids = list(g.token_ids)
            alp = lp_of(g.logprobs, aids)
            body = aids[:-1] if aids and aids[-1] == IM_END else aids
            text = tok.decode(body, skip_special_tokens=False)
            C["answer " + str(g.finish_reason)] += 1
            n_tok += len(tids) + len(close) + len(aids)
            fo.write(json.dumps({"sid": p["sid"], "variant": p["variant"], "sample": j, "prompt_ids": ids,
                                 "think_ids": tids, "think_lp": tlp, "think_end": end, "close_ids": close,
                                 "answer_ids": aids, "answer_lp": alp, "answer_finish": g.finish_reason,
                                 "text": text}) + "\n")
    print("ROLLOUT %d samples | %s | completion tokens %d | %.0f s" % (len(meta), dict(C), n_tok, time.time() - t0),
          flush=True)
    return C, n_tok


if __name__ == "__main__":
    main()
