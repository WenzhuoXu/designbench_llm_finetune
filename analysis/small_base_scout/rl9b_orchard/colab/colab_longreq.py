#!/usr/bin/env python3
"""One long completion through the Colab tunnel + gateway, read the way dopt/llm.py reads it (urllib, json.loads on the
raw body). Prints seconds, leading padding bytes, finish reason and completion tokens; the key is read from
~/.colab_vllm (line 2) and never printed.  colab_longreq.py [max_tokens]"""
import json, os, sys, time, urllib.request

lines = open(os.path.expanduser("~/.colab_vllm")).read().splitlines()
url, key = lines[0].split(",")[0].rstrip("/"), lines[1].strip()
n = int(sys.argv[1]) if len(sys.argv) > 1 else 14000
body = {"model": "base", "prompt": "Write a long, detailed history of bridge engineering, chapter by chapter.\n\n",
        "max_tokens": n, "ignore_eos": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
t0 = time.time()
with urllib.request.urlopen(req, timeout=3600) as r:
    raw = r.read()
dt = time.time() - t0
pad = len(raw) - len(raw.lstrip())
d = json.loads(raw)
c = d["choices"][0]
print("long request: %.0f s, HTTP 200, %d leading padding bytes, finish %s, completion tokens %s, %.1f tok/s"
      % (dt, pad, c.get("finish_reason"), d.get("usage", {}).get("completion_tokens"),
         (d.get("usage", {}).get("completion_tokens") or 0) / dt))
