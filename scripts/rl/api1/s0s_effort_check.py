"""api1 S0s preflight: does the served chat template render reasoning_effort from chat_template_kwargs?
One chat request (max_tokens 1) with {enable_thinking: true, reasoning_effort: E}, the prompt token ids detokenized by
the server; exit 0 when the effort paragraph ("Reasoning effort is set to E") is in the rendered prompt, 3 when not,
2 on a request error.  usage: python s0s_effort_check.py URL [E]   (URL ends in /v1)
"""
import json
import sys
import urllib.request

url, eff = sys.argv[1].rstrip("/"), (sys.argv[2] if len(sys.argv) > 2 else "low")
root = url[:-3] if url.endswith("/v1") else url


def post(u, body):
    req = urllib.request.Request(u, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


try:
    j = post(url + "/chat/completions", {"model": "base", "messages": [{"role": "user", "content": "Say ok."}],
                                         "max_tokens": 1, "temperature": 0,
                                         "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": eff},
                                         "return_token_ids": True})
    ids = j.get("prompt_token_ids")
    if not ids:
        print("no prompt_token_ids in the reply"); sys.exit(2)
    text = post(root + "/detokenize", {"model": "base", "tokens": ids}).get("prompt") or ""
except Exception as e:                                       # noqa: BLE001
    print("request failed: %s" % str(e)[:300]); sys.exit(2)
want = "Reasoning effort is set to %s" % eff
ok = want in text
print("effort check: %r %s in the rendered prompt (%d tokens)" % (want, "FOUND" if ok else "NOT found", len(ids)))
i = text.find("Reasoning effort")
print("  ...%s..." % text[max(0, i - 40):i + 160].replace("\n", "\\n") if i >= 0 else "  (no 'Reasoning effort' text)")
sys.exit(0 if ok else 3)
