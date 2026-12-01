"""kshot2 R rows (GPU, coordinator's build order 12-01): the base model's own think samples on the R prompts, kept as
vLLM's token ids, turned into training rows with per-token weights.

    python kshot2_rthink.py --prompts r_prompts.jsonl --model MODEL --out r_rows.jsonl [--max-think 2048] [--keep 64]

Prompt: apply_chat_template([system, user], add_generation_prompt=True) with the template's defaults (the xhigh
reasoning line in the system turn, an open '<think>\\n'), as the phase-0 SIB arm served it (think_client without
--reasoning-effort). Sampling (offline vLLM engine with phase0b's server settings: bf16, max-model-len 32768,
gpu-memory-utilization .92, max-num-seqs 48, prefix caching): temperature 1.0, top_k 20, top_p 0.95, at most
--max-think tokens, stop at '</think>' (a stop token id), a seed per prompt (sha1 of the sid).
Row (supervise 'token_ids', sft_rows.row_sample): prompt_ids = the rendered prompt, completion_ids = the sampled think
tokens as vLLM returned them (+ '</think>' when the sample closed its think and the id is not already last), mask = 1
on the first --keep think tokens and on a self-written '</think>', .1 on the rest of the think; no answer is generated
(an answer would weigh 0). A sample that ends on '<|im_end|>' / '<|endoftext|>' inside the think keeps its think tokens
without that token (counted).
"""
import argparse
import collections
import hashlib
import json
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-think", type=int, default=2048)
    ap.add_argument("--keep", type=int, default=64)
    ap.add_argument("--max-num-seqs", type=int, default=48)
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs (kshot4 on Orchard: 4, CUDA graphs on)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--no-tp-fusion", action="store_true", help="vLLM 0.29's TP fusion passes off (kshot3's engine: "
                    "their FlashInfer JIT does not build on Orchard)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model)
    THINK_END = tok.convert_tokens_to_ids("</think>")
    IM_END = tok.convert_tokens_to_ids("<|im_end|>")
    EOT = tok.convert_tokens_to_ids("<|endoftext|>")
    assert tok.encode("</think>", add_special_tokens=False) == [THINK_END]
    P = [json.loads(l) for l in open(a.prompts, encoding="utf-8") if l.strip()]
    ids_all = []
    for p in P:
        msgs = [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}]
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        ids = list(ids if isinstance(ids, list) else ids["input_ids"])
        if not tok.decode(ids[-4:]).endswith("<think>\n"):
            raise SystemExit("prompt of %s does not end with '<think>\\n'" % p["sid"])
        if "Reasoning effort is set to xhigh" not in tok.decode(ids[:80]):
            raise SystemExit("prompt of %s has no xhigh reasoning line" % p["sid"])
        ids_all.append(ids)
    t0 = time.time()
    extra = {}
    if a.tp > 1:
        extra["tensor_parallel_size"] = a.tp
    if a.no_tp_fusion:
        extra["compilation_config"] = {"pass_config": {"fuse_allreduce_rms": False, "enable_sp": False,
                                                       "fuse_gemm_comms": False}}
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=32768, gpu_memory_utilization=a.gpu_memory_utilization,
              max_num_seqs=a.max_num_seqs, enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0},
              **extra)
    print("engine ready %.0f s" % (time.time() - t0), flush=True)
    sps = [SamplingParams(temperature=1.0, top_k=20, top_p=0.95, max_tokens=a.max_think, stop_token_ids=[THINK_END],
                          seed=int(hashlib.sha1(("kshot2-r|" + p["sid"]).encode()).hexdigest()[:8], 16),
                          skip_special_tokens=False) for p in P]
    t1 = time.time()
    outs = llm.generate([{"prompt_token_ids": ids} for ids in ids_all], sps)
    print("generated %d samples in %.0f s" % (len(outs), time.time() - t1), flush=True)
    C = collections.Counter()
    lens = []
    with open(a.out, "w", encoding="utf-8") as fo:
        for p, ids, o in zip(P, ids_all, outs):
            g = o.outputs[0]
            comp = list(g.token_ids)
            fin, sr = g.finish_reason, g.stop_reason
            if fin == "length":
                end = "budget"
            elif sr == THINK_END or (comp and comp[-1] == THINK_END):
                end = "closed"
                if not comp or comp[-1] != THINK_END:
                    comp.append(THINK_END)
                    C["</think> appended (not in vLLM's ids)"] += 1
            else:
                end = "eos"
                while comp and comp[-1] in (IM_END, EOT):
                    comp.pop()
            C["think " + end] += 1
            if not comp:
                C["empty sample dropped"] += 1
                continue
            mask = [1.0 if i < a.keep else 0.1 for i in range(len(comp))]
            if end == "closed":
                mask[-1] = 1.0
            lens.append(len(comp))
            fo.write(json.dumps({"supervise": "token_ids", "domain": p["variant"], "tier": "kshot2_r", "sid": p["sid"],
                                 "instance": p["problem_id"], "prompt_ids": ids, "completion_ids": comp, "mask": mask,
                                 "messages": [{"role": "system", "content": p["system"]},
                                              {"role": "user", "content": p["user"]}],
                                 "kshot2": {"move": p["move"], "t": p["t"], "k": p["k"], "think_end": end,
                                            "think_tokens": len(comp), "finish": fin, "stop_reason": sr}},
                                ensure_ascii=False) + "\n")
    lens.sort()
    print("R rows %d | %s | think tokens median %d, p10 %d, p90 %d" % (
        len(lens), dict(C), lens[len(lens) // 2], lens[len(lens) // 10], lens[9 * len(lens) // 10]))
    print("KSHOT2_RTHINK_DONE", flush=True)
    if a.tp > 1:                       # a TP engine's workers can hang the exit while holding the GPUs (Orchard 178586)
        import os
        import sys
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
