"""OpenRouter key figures (usage, limit, remaining, USD) for the teacher reference line; prints numbers only.
The key is read from the key file and sent only in the Authorization header (as dopt.pilot.key_usage does)."""
import json, os, sys, urllib.request

kf = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/.openrouter_key")
with open(kf, encoding="utf-8") as f:
    h = {"Authorization": "Bearer " + f.read().strip()}
with urllib.request.urlopen(urllib.request.Request("https://openrouter.ai/api/v1/key", headers=h), timeout=30) as r:
    d = json.loads(r.read())["data"]
print(json.dumps({"usage": d.get("usage"), "limit": d.get("limit"), "limit_remaining": d.get("limit_remaining")}))
