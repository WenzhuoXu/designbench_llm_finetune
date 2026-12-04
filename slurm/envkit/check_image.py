"""Run inside the dopt_b1 image: import every package of the B1 stack and print its version against the pin;
with --gpu also run one flash-attn and one causal-conv1d kernel; with --vllm MODEL load MODEL in vLLM at TP1 and
generate one reply. Exit 0 only if every import matched its pin (and the GPU / vLLM parts, when asked, ran)."""
import argparse
import importlib
import importlib.metadata as md
import os
import sys
import time

PINS = {  # distribution -> (import name, version of the live Orchard envs/verl stack, 2026-12-03)
    "torch": ("torch", "2.13.0+cu130"),
    "vllm": ("vllm", "0.29.0"),
    "flashinfer-python": ("flashinfer", "0.6.18"),
    "nvidia-cutlass-dsl": ("cutlass", "4.6.2"),
    "flash-linear-attention": ("fla", "0.5.2"),
    "transformers": ("transformers", "5.12.1"),
    "tensordict": ("tensordict", "0.10.0"),
    "flash_attn": ("flash_attn", "2.8.3"),
    "TransferQueue": ("transfer_queue", "0.1.11"),
    "accelerate": ("accelerate", "1.16.0"),
    "verl": ("verl", "0.10.0.dev0"),
    "causal-conv1d": ("causal_conv1d", "1.7.0"),
    "nvidia-nccl-cu13": (None, "2.29.7"),
    "peft": ("peft", "0.21.0"),
    "ray": ("ray", "2.60.1"),
}
VERL_COMMIT = "4f8f090af34bb5962e78dccb0f061a5dd52df13d"


def check_imports():
    bad = 0
    for dist, (mod, want) in PINS.items():
        try:
            got = md.version(dist)
            if mod:
                importlib.import_module(mod)
            ok = got == want
        except Exception as e:  # noqa: BLE001
            got, ok = "ERROR %s: %s" % (type(e).__name__, str(e)[:160]), False
        bad += not ok
        print("%-4s %-24s %-22s want %s" % ("OK" if ok else "BAD", dist, got, want))
    head = open("/opt/verl/.git_head").read().strip() if os.path.exists("/opt/verl/.git_head") else "?"
    import verl
    print("verl from", os.path.dirname(verl.__file__), "commit", head, "OK" if head == VERL_COMMIT else "BAD")
    bad += head != VERL_COMMIT
    import transformers.utils.import_utils as iu
    print("transformers sees causal_conv1d:", iu.is_causal_conv1d_available(), "| flash_attn_2:",
          iu.is_flash_attn_2_available())
    try:  # what Qwen3.5's GatedDeltaNet will call (None = torch fallback)
        import transformers.models.qwen3_5.modeling_qwen3_5 as q35
        print("qwen3_5 GDN kernels: causal_conv1d_fn", getattr(q35, "causal_conv1d_fn", "?") is not None,
              "| chunk_gated_delta_rule", getattr(q35, "chunk_gated_delta_rule", "?") is not None,
              "| fast path", getattr(q35, "is_fast_path_available", "?"))
    except Exception as e:  # noqa: BLE001
        print("qwen3_5 modeling import:", type(e).__name__, str(e)[:160])
    for v in ("ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "HIP_VISIBLE_DEVICES"):
        print("env %s=%s" % (v, os.environ.get(v, "<unset>")))
        bad += v in os.environ
    return bad


def check_gpu():
    import torch
    from causal_conv1d import causal_conv1d_fn
    from flash_attn import flash_attn_func
    dev = "cuda"
    print("gpu", torch.cuda.get_device_name(0), "| torch cuda", torch.version.cuda, "| nccl", torch.cuda.nccl.version())
    x = torch.randn(2, 64, 128, device=dev, dtype=torch.bfloat16)
    w = torch.randn(64, 4, device=dev, dtype=torch.bfloat16)
    y = causal_conv1d_fn(x, w, None, activation="silu")
    ref = torch.nn.functional.silu(torch.nn.functional.conv1d(x.float(), w.float().unsqueeze(1), padding=3,
                                                              groups=64)[..., :128])
    print("causal_conv1d max abs diff vs torch conv1d: %.4f" % (y.float() - ref).abs().max().item())
    q = torch.randn(1, 128, 8, 64, device=dev, dtype=torch.bfloat16)
    o = flash_attn_func(q, q, q, causal=True)
    print("flash_attn out", tuple(o.shape), o.dtype)
    import cutlass  # noqa: F401  (FlashInfer's GDN prefill on H100 imports it)
    return 0


def check_vllm(model, max_len, gpu_mem):
    from vllm import LLM, SamplingParams
    t0 = time.time()
    # Qwen3.8-27B at TP 1 runs out of memory in vLLM's CUDA-graph memory profiling at 0.90 (jobs 180101, 180171) and
    # at 0.85 (180178); the OOM surfaces as "torch_call_dispatcher aten::new_empty API call failed"
    llm = LLM(model=model, tensor_parallel_size=1, max_model_len=max_len, gpu_memory_utilization=gpu_mem,
              enforce_eager=False, enable_prefix_caching=False)
    t1 = time.time()
    out = llm.chat([{"role": "user", "content": "In two sentences: why does a slender column buckle before it yields?"}],
                   SamplingParams(temperature=0.0, max_tokens=384))
    text = out[0].outputs[0].text
    print("vLLM load %.0f s, generate %.0f s, %d tokens" % (t1 - t0, time.time() - t1, len(out[0].outputs[0].token_ids)))
    print("REPLY >>>", text[-1200:].replace("\n", " "))
    return 0 if text.strip() else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--vllm", default="")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--vllm-only", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.vllm_only:
        sys.exit(check_vllm(a.vllm, a.max_len, a.gpu_mem))
    print("python", sys.version.split()[0], sys.executable, "| image", os.environ.get("DOPT_IMAGE", "?"))
    bad = check_imports()
    if a.gpu:
        bad += check_gpu()
    if a.vllm:
        # the chain's vLLM stages start the server with PYTHONPATH and LD_LIBRARY_PATH unset: do the same here
        import subprocess
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "LD_LIBRARY_PATH")}
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--vllm-only", "--vllm", a.vllm,
                            "--max-len", str(a.max_len), "--gpu-mem", str(a.gpu_mem)], env=env)
        print("vLLM TP1 (PYTHONPATH, LD_LIBRARY_PATH unset): rc", r.returncode)
        if r.returncode != 0:  # once more with synchronous launches, so the error names the kernel that failed
            env["CUDA_LAUNCH_BLOCKING"] = "1"
            d = subprocess.run([sys.executable, os.path.abspath(__file__), "--vllm-only", "--vllm", a.vllm,
                                "--max-len", str(a.max_len), "--gpu-mem", str(a.gpu_mem)], env=env)
            print("vLLM TP1 with CUDA_LAUNCH_BLOCKING=1 (diagnosis only): rc", d.returncode)
        bad += r.returncode != 0
    print("CHECK_IMAGE", "PASS" if bad == 0 else "FAIL (%d)" % bad)
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
