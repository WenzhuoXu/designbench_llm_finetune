"""One harness-shaped request to the Qwen4 server: /v1/completions from token ids (the reference tokenizer's render of
a short chat), stop at the '</think>' id, return_token_ids. Logs whether the fields the harness relies on come back.
usage: PYTHONPATH=<repo_q4>:<pylib> DOPT_TRUST_REMOTE_CODE=1 python smoke.py <url root> <snapshot>"""
import json, sys, time, urllib.request
from dopt.llm import load_tokenizer
from dopt.context import render_ids
root, snap = sys.argv[1].rstrip("/"), sys.argv[2]
tok = load_tokenizer(snap)
P = render_ids(tok, [{"role": "user", "content": "A steel rod of 1 m carries 10 kN. Pick a diameter. Be brief."}])
end = tok.convert_tokens_to_ids("</think>")
body = {"model": "qwen4", "prompt": P, "max_tokens": 1500, "seed": 7, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
        "min_p": 0.0, "stop_token_ids": [end], "skip_special_tokens": False, "include_stop_str_in_output": True,
        "return_token_ids": True}
t0 = time.time()
r = json.loads(urllib.request.urlopen(urllib.request.Request(root + "/v1/completions", data=json.dumps(body).encode(),
                                      headers={"Content-Type": "application/json"}), timeout=600).read())
ch = r["choices"][0]; ids = ch.get("token_ids")
print("smoke: %.1f s, prompt %d tok, finish %s, stop_reason %s, token_ids %s (%s), last id %s, text head %r" % (
    time.time() - t0, len(P), ch.get("finish_reason"), ch.get("stop_reason"), "present" if ids is not None else "MISSING",
    len(ids) if ids is not None else "-", ids[-1] if ids else "-", (ch.get("text") or "")[:160]))
