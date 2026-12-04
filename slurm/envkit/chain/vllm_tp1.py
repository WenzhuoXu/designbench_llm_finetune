"""Qwen3.8-27B in plain vLLM at TP 1, one reply: python vllm_tp1.py MODEL GPU_MEM [no_mm] [seqs=N]. no_mm = the stages'
--limit-mm-per-prompt image 0 / video 0 (no vision-encoder profiling)."""
import sys
import time


def main():
    from vllm import LLM, SamplingParams
    model, gpu_mem = sys.argv[1], float(sys.argv[2])
    kw = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if "no_mm" in sys.argv[3:] else {}
    for a in sys.argv[3:]:
        if a.startswith("seqs="):      # vLLM's default 1024 exceeds the 27B's GDN-state blocks at TP 1 (325 at 0.90)
            kw["max_num_seqs"] = int(a.split("=", 1)[1])
    t0 = time.time()
    llm = LLM(model=model, tensor_parallel_size=1, max_model_len=4096, gpu_memory_utilization=gpu_mem,
              enforce_eager=False, enable_prefix_caching=False, **kw)
    t1 = time.time()
    out = llm.chat([{"role": "user", "content": "In two sentences: why does a slender column buckle before it yields?"}],
                   SamplingParams(temperature=0.0, max_tokens=384))
    print("VLLM_TP1 OK: load %.0f s, generate %.0f s, %d tokens"
          % (t1 - t0, time.time() - t1, len(out[0].outputs[0].token_ids)))
    print("REPLY >>>", out[0].outputs[0].text[-600:].replace("\n", " "))


if __name__ == "__main__":   # vLLM starts its engine core with spawn: the main module must be import-safe
    main()
