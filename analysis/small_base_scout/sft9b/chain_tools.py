"""Helpers for the 9B SFT chain run (dopt9b_sft.sh stage 3).

  pick ROWS K OUT          first K rows of each family (file order) -> OUT
  problem SRC OUT          first problem of SRC with budget_B = 1 (one counted call: one reply through the harness)
  adapter DIR              LoRA modules in DIR/adapter_model.safetensors, r and alpha from adapter_config.json
  episode DIR              the reply of the one-call episode(s) in DIR: outcome, thinking tokens, action
"""
import glob
import json
import sys
from collections import Counter


def pick(src, k, out):
    seen = Counter()
    with open(out, "w") as f:
        for line in open(src):
            if not line.strip():
                continue
            d = json.loads(line)["domain"]
            if seen[d] < int(k):
                f.write(line)
                seen[d] += 1
    print("picked", dict(seen))


def problem(src, out):
    r = json.loads(next(l for l in open(src) if l.strip()))
    r["budget_B"] = 1
    open(out, "w").write(json.dumps(r) + "\n")
    print("problem", r["problem_id"], "budget_B 1")


def adapter(d):
    from safetensors import safe_open
    cfg = json.load(open(d + "/adapter_config.json"))
    with safe_open(d + "/adapter_model.safetensors", "pt") as f:
        keys = list(f.keys())
        a = [k for k in keys if "lora_A" in k]
        kinds = Counter(k.split(".lora_A")[0].rsplit(".", 1)[-1] for k in a)
        dt = f.get_tensor(a[0]).dtype
    print("adapter: %d lora_A modules %s, r %s alpha %s, dtype %s" % (len(a), dict(sorted(kinds.items())), cfg.get("r"),
                                                                      cfg.get("lora_alpha"), dt))


def episode(d):
    for p in sorted(glob.glob(d + "/**/*.jsonl", recursive=True)):
        recs = [json.loads(l) for l in open(p) if l.strip()]
        foot = recs[-1]
        for r in recs:
            if r.get("type") != "decision":
                continue
            rep = r.get("reply") or {}
            o = r["outcome"]
            print("decision t=%s outcome %s action %s | think tokens %s, think_end %s, forced %s" % (
                r["t"], o["kind"], o.get("action_text"), rep.get("think_tokens"), rep.get("think_end"),
                rep.get("forced_close")))
            print("shown: " + (r.get("shown") or "")[:400].replace("\n", " / "))
        print("footer type %s failed %s score %s" % (foot.get("type"), foot.get("failed"),
                                                     json.dumps(foot.get("score"))[:200]))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"pick": pick, "problem": problem, "adapter": adapter, "episode": episode}[cmd](*args)
