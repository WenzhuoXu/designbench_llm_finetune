"""kshot1 diagnostic (GPU): the base model's weighted NLL on kshot1 rows through Policy.logprobs with the trainer's
long-sequence settings vs with them switched off (grpo.offload_min_tokens / layer_segment / seq_chunk large), on the
same rows, and a third reading cut to the first 8,000 tokens (under every long-sequence threshold). A large gap between
the readings means the long-sequence path changes the result.

    python kshot1_nll_check.py --config CFG --rows dev.jsonl [--n 3]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    import torch
    from llm_finetune.rl_dataxp import trainer as TR
    from llm_finetune.rl_dataxp.conseq_format import encode_user_spans
    rows = [json.loads(l) for l in open(a.rows, encoding="utf-8") if l.strip()][:a.n]
    modes = os.environ.get("NLL_MODES", "trainer,plain").split(",")
    for mode in modes:
        cfg = TR.load_config(a.config, [])
        cfg["run_dir"] = "/tmp/kshot1_nll_check"
        if mode in ("plain", "eager"):
            cfg["grpo"].update(offload_min_tokens=10 ** 9, layer_segment=None, seq_chunk=10 ** 9)
        if mode == "eager":                            # attention forced to eager (no sdpa)
            cfg["model"]["attn_implementation"] = "eager"
        policy = TR.Policy(cfg, torch.device("cuda", 0))
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg["model"]["path"], trust_remote_code=True)
        with torch.no_grad():
            for r in rows:
                e = encode_user_spans(tok, r["messages"])
                pi = e["prompt_ids"]                    # sanity: the state text itself (tokens 200..2200)
                lp, _ = policy.logprobs(pi[:200], pi[200:2200], 1.0)
                print("%-7s %-10s state text, tokens 200..2200: all-token NLL %.3f" % (
                    mode, r["domain"], float(-lp.float().mean())), flush=True)
                hf = policy.model(input_ids=torch.tensor([pi[:2200]], device=policy.device)).logits[0, 199:2199].float()
                nll = torch.nn.functional.cross_entropy(hf, torch.tensor(pi[200:2200], device=policy.device))
                print("%-7s %-10s state text through model(...).logits: NLL %.3f" % (mode, r["domain"], float(nll)),
                      flush=True)
                for cut in (None, 8000):
                    if mode == "eager" and cut is None:
                        continue
                    P, C = e["prompt_ids"], e["completion_ids"]
                    m = e["mask"]
                    if cut is not None:
                        keep = max(0, cut - len(P))
                        if keep == 0:
                            continue
                        C, m = C[:keep], m[:keep]
                    lp, _ = policy.logprobs(P, C, 1.0)
                    lp = lp.float().cpu()
                    w = torch.tensor(m)
                    one = w >= 1
                    print("%-7s %-10s tokens %5d+%5d cut %-5s | weighted NLL %.3f | weight-1 NLL %.3f | all-token NLL %.3f" % (
                        mode, r["domain"], len(P), len(C), cut, float(-(lp * w).sum() / w.sum()),
                        float(-lp[one].mean()), float(-lp.mean())), flush=True)
        del policy
        torch.cuda.empty_cache()
    print("KSHOT1_NLL_CHECK_DONE")


if __name__ == "__main__":
    main()
