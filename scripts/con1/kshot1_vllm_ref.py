"""kshot1 diagnostic: reference NLL from a vLLM server (prompt_logprobs) on the same token ids the trainer scores.

    python kshot1_vllm_ref.py --url http://127.0.0.1:PORT/v1 --tokenizer MODEL --rows dev.jsonl [--n 1] [--cap 8000]

Per row: ids = encode_user_spans' prompt_ids + completion_ids, cut to --cap tokens; one /completions request with the
ids as the prompt, max_tokens 1, prompt_logprobs 0 (the log-prob of every prompt token given the ones before it).
Prints the NLL on the state text (tokens 200..2200, as kshot1_nll_check.py's sanity reading) and on the weighted part
inside the cap (weighted, weight-1 tokens, all tokens), to compare with kshot1_nll_check.py's HF numbers.
"""
import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--cap", type=int, default=8000)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from llm_finetune.rl_dataxp.conseq_format import encode_user_spans
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    rows = [json.loads(l) for l in open(a.rows, encoding="utf-8") if l.strip()][:a.n]
    for r in rows:
        e = encode_user_spans(tok, r["messages"])
        P, C, m = e["prompt_ids"], e["completion_ids"], e["mask"]
        ids = (P + C)[:a.cap]
        body = {"model": "base", "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0}
        req = urllib.request.Request(a.url.rstrip("/") + "/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as resp:
            j = json.load(resp)
        pl = j["choices"][0]["prompt_logprobs"]
        lp = []
        for i, d in enumerate(pl):
            if d is None:
                lp.append(None)
                continue
            x = d.get(str(ids[i])) or d.get(ids[i])
            lp.append(float(x["logprob"]) if isinstance(x, dict) else float(x))
        st = [-x for x in lp[200:2200] if x is not None]
        print("vllm %-10s state text, tokens 200..2200: NLL %.3f" % (r["domain"], sum(st) / len(st)), flush=True)
        k = len(ids) - len(P)
        if k > 0:
            comp = lp[len(P):len(ids)]
            w = m[:k]
            num = sum(-x * ww for x, ww in zip(comp, w))
            one = [-x for x, ww in zip(comp, w) if ww >= 1]
            print("vllm %-10s tokens %5d+%5d cut %d | weighted NLL %.3f | weight-1 NLL %.3f | all-token NLL %.3f" % (
                r["domain"], len(P), k, a.cap, num / sum(w), sum(one) / max(1, len(one)), -sum(comp) / len(comp)),
                flush=True)
    print("KSHOT1_VLLM_REF_DONE")


if __name__ == "__main__":
    main()
