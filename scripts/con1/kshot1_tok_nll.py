"""kshot1 diagnostic (GPU): per-token NLL of the base model on one kshot1 row: quantiles over the state text and over
the result block, NLL by 1,000-token window of position, and the first result message token by token.

    python kshot1_tok_nll.py --config CFG --rows dev.jsonl [--line 0] [--cap 9000]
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
    ap.add_argument("--line", type=int, default=0)
    ap.add_argument("--cap", type=int, default=9000)
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    from llm_finetune.rl_dataxp import trainer as TR
    from llm_finetune.rl_dataxp.conseq_format import encode_user_spans
    cfg = TR.load_config(a.config, [])
    cfg["run_dir"] = "/tmp/kshot1_tok_nll"
    cfg["grpo"].update(offload_min_tokens=10 ** 9, layer_segment=None, seq_chunk=10 ** 9)
    tok = AutoTokenizer.from_pretrained(cfg["model"]["path"], trust_remote_code=True)
    policy = TR.Policy(cfg, torch.device("cuda", 0))
    row = [json.loads(l) for l in open(a.rows, encoding="utf-8") if l.strip()][a.line]
    e = encode_user_spans(tok, row["messages"])
    ids = (e["prompt_ids"] + e["completion_ids"])[:a.cap]
    P = len(e["prompt_ids"])
    with torch.no_grad():
        logits = policy.model(input_ids=torch.tensor([ids], device=policy.device)).logits[0].float()
        lp = torch.log_softmax(logits[:-1], -1)
        tgt = torch.tensor(ids[1:], device=policy.device)
        nll = (-lp.gather(1, tgt[:, None])[:, 0]).cpu()
        top = lp.argmax(-1).cpu()
    q = lambda v: "median %.2f p90 %.2f mean %.2f max %.2f" % (float(v.median()), float(v.quantile(.9)), float(v.mean()),  # noqa: E731
                                                            float(v.max()))
    print("row %d %s: %d tokens (state %d)" % (a.line, row["domain"], len(ids), P))
    print("state text NLL: %s" % q(nll[100:P - 1]))
    print("result block NLL: %s" % q(nll[P - 1:]))
    for s in range(0, len(ids) - 1, 1000):
        print("  tokens %5d-%5d: mean NLL %.2f, median %.2f" % (s, s + 1000, float(nll[s:s + 1000].mean()),
                                                                float(nll[s:s + 1000].median())))
    print("first result message, token by token (position, NLL, token, the model's top token):")
    for i in range(P - 1, min(P - 1 + 160, len(ids) - 1)):
        print("  %5d %6.2f %-22r top %r" % (i + 1, float(nll[i]), tok.decode([ids[i + 1]]), tok.decode([int(top[i])])))
    print("KSHOT1_TOK_NLL_DONE")


if __name__ == "__main__":
    main()
