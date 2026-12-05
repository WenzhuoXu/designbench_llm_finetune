# Qwen4-35B-A3B base measurement on drc GPU 4 (set up 12-05 afternoon; runs after the 9B round-3 evaluation)

**Order.** Coordinator, 12-05; the owner approved it as "好 就这么安排". One base measurement of Qwen/Qwen4-35B-A3B on drc GPU 4,
to decide whether it becomes the larger-model candidate.
- **Settings.** The same held-out measurement as base 27B / base 9B: v4 heldout, the same 40 problems, seed 0, B 40,
  format v2, answer cap 1,024, thinking on.
- **Report.** S_B per family beside base 27B and 9B r3, refusals per decision, thinking tokens per decision, and how
  thinking ends.

**Job.** drc j3061 (`code/eval_q4.sh`).
- It waits for `meas_r3/EVAL_DONE`. Only the round-3 eval j3058 writes it, and only when that eval succeeds. The order
  and priority of round 3 are therefore unchanged.
- It then takes `/home/wxu/dopt_9b/gpu4.lock`, waits for GPU 4 to be empty, and serves.
- Then `code/measure_q4.sh` (CONC 10 per family, 40 episodes at once), the table, and a Drive backup to
  `gdrive:dopt_backup/drc/storage/qwen4/meas_q4`.
- Output: drc `/storage/wxu/qwen4/meas_q4`. Log lines tagged `[q4]` go to `/home/wxu/dopt_9b/LOG.txt` and to
  `/storage/wxu/qwen4/logs/eval_q4.log`.

## Model and server
- **Weights.** `Qwen/Qwen4-35B-A3B-FP8`, revision `4d35041fcd017a5608bd83bb65388757919d029c`.
  - 33 shards, 60.2 GB, in drc `/storage/wxu/huggingface` (content-addressed store).
  - BF16 is 113.6 GB and does not fit the 96 GB card.
- **Image.** `vllm/vllm-openai:qwen4`, amd64 digest `sha256:5db74326…` (the one vLLM PR #71847 pins).
  - Contents: vLLM build f247de72, torch 2.14.0+cu132 with sm_120 in its arch flags, transformers 5.24.1, flashinfer
    0.7.6 with the CAKE kernels. `Qwen4MoeForConditionalGeneration` is registered.
  - drc has no docker, podman or apptainer, but unprivileged user namespaces and `/usr/bin/bwrap` work.
  - `scripts/pull_image.py` pulls the image from registry-1.docker.io by digest, checks sha256 per layer, and applies
    the layers with whiteouts into `/storage/wxu/qwen4/image/rootfs` (24 GB).
  - `code/vllm_q4.sh` runs it under bubblewrap:
    - the host driver 615.71.09 libraries are bound into `/usr/local/nvidia/lib64` (what nvidia-container-toolkit does);
    - all `/dev/nvidia*` nodes are bound, with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4` as in every drc
      job;
    - host network, vLLM on 127.0.0.1.
- **Serving flags.** The published single-GPU FP8 recipe (recipes.vllm.ai, rtx_pro_6000 render): `--trust-remote-code
  --enable-prefix-caching --disable-flashinfer-autotune --attention-config.indexer_kv_dtype fp8 --reasoning-parser
  qwen4`. These choices differ from it:
  - **MTP speculative decoding off.**
    - The 27B and 9B measurements sampled without it.
    - vLLM issue #55357 reports MTP repetition collapse in thinking on SM120 for the previous Qwen line.
    - Off removes that SM120-specific risk to the quality reading. The cost is about 1 h more wall time (estimate).
  - **KV cache fp8 instead of the recipe's nvfp4.**
    - Upstream gated QSA NVFP4 off on compute capability 12.0 (PR #72026).
    - Issue #72074 reports an illegal memory access in `qsa_select_paged_decode` on sm_120 with NVFP4.
    - In this image's `qwen4_exp/nvidia/qsa.py`, fp8 KV is accepted for capability ≥ 8.9. NVFP4 on SM12x needs CAKE.
    - fp8 is the 5090 recipe's default (PR #71847). It served on an RTX PRO 6000 slice (PR #72026 comment).
    - fp8 KV is also closer to full precision than nvfp4.
  - **Other settings.**
    - `--max-num-seqs 48`: vLLM's default of 1024 exceeds the linear-attention cache blocks.
    - `--max-model-len 131072`: the harness's value.
    - `--gpu-memory-utilization 0.85`: issue #58960 reports a CUDA-graph OOM at 0.90.
    - Python frontend (`VLLM_USE_RUST_FRONTEND=0`): the harness's `/v1/completions` token-id requests are known to
      work there.
    - The n-gram (PLE) table stays where vLLM puts it for FP8 by default: 20.5 GB of pinned host RAM. drc has 93 GiB
      in total.
  - **Fallbacks, logged if used.** First kv `auto` (bf16), then kv `auto` with `--enforce-eager`.
  - After the server is ready, `scripts/smoke.py` sends one harness-shaped request and logs whether the response
    carries `token_ids`, `finish_reason` and the stop at `</think>`.

## Harness mapping (`repo_q4` = commit 55159df's `dopt` + two env switches, `repo_q4/Q4_PATCH.txt`)
- **Prompt rendering.**
  - Prompts are rendered with **Qwen4's reference tokenizer** (`DOPT_TRUST_REMOTE_CODE=1`). It needs `tiktoken` 0.14,
    installed with `--target` into `/storage/wxu/qwen4/pylib`; the bundle env is untouched.
  - transformers' static import scan also wants `xgrammar`, which is used only for structured outputs. A stub in
    `pylib/` raises on any use.
  - Checked on 200 of the 5,472 prompts logged in the base-27B heldout episodes (`scripts/test_tok.py`):
    - 198 are identical to the Jinja-compat tokenizer.
    - 2 differ where quoted history contains a literal `</think>` or `<tool_call>`. The reference tokenizer keeps
      these as text; that is its anti-injection rule.
  - Control ids: `<think>` 248068, `</think>` 248069, `<|im_end|>` 248046.
- **Thinking effort.** `reasoning_effort` is left unset, so the template's default `high` applies. The rendered
  system line is "Reasoning effort is set to high."
  - The template has no token-budget parameter.
  - `preserve_thinking: False` stays as in every measurement.
  - The generation prompt ends `<|im_start|>assistant\n<think>`.
- **Think budget.** Kept at 8,000 tokens with a forced close, the same as the 27B and 9B arms, so S_B is comparable.
- **Forced close text.**
  - Qwen4's template writes the trimmed reasoning, then `</think>` directly before the answer. The Qwen3.x form is
    `\n</think>\n\n`.
  - The forced close is therefore `DOPT_CLOSE_TEXT='</think>'` (ids [248069]).
  - A natural close keeps the sampled `</think>`, as before.
- **Sampling.** Qwen4 card, thinking mode: T 1.0, top-p .95, top-k 20, min-p 0, presence 0.
- **Arm.** Method `base_qwen4_35b_a3b`, actor `Qwen/Qwen4-35B-A3B-FP8@4d35041f`.
- **Table.**
  - Re-scored with the round-3, round-2, round-1, base-9B and base-27B arms.
  - Pairs: Qwen4 − 27B, Qwen4 − r3 9B, Qwen4 − base 9B, 27B − r3.
  - Reference column: base 27B.
  - `scripts/think_ends.py` gives closed / budget / im_end fractions per family. For comparison, base 27B ends at the
    budget on .55–.74 of decisions; 9B r2 on .005–.07.

## Not verified before the run
- No GPU test was possible before the run: GPU 4 is held by round 3 and then the round-3 eval. Serving on sm_120 rests
  on the image's arch flags, its fp8 QSA code path, and the upstream reports above.
- Speed and KV fill on this card are not measured. The run time estimate is 2.5–3.5 h.
