"""T1pub verify with the stored solver results in place of a re-solve: how many stored requests then differ from the rebuilt prompt."""
import glob, json, sys, difflib, inspect
sys.path.insert(0, "/project/community/wxu2/dopt_b1_9b/harness_rs1")
from dopt import replay
from dopt.replay import build_messages, context_record
from dopt.episode import Episode
from dopt import families as registry
R = "/project/community/wxu2/dopt_b1_9b"
fac = None
for n in ("make_env", "env_for", "get_env", "make", "env_factory"):
    if hasattr(registry, n): fac = getattr(registry, n); break
print("factory", fac)
shown = 0
for a in ("fcr1_eval/meas/runs/sft/episodes_T1pub/fcr1_qwen35_9b_g17", "mpr1_eval/meas/runs/sft/episodes_T1pub/mpr1_qwen35_9b_g72"):
    for f in sorted(glob.glob(f"{R}/{a}/*.jsonl")):
        L = [json.loads(l) for l in open(f)]
        env = fac(L[0]["family"])
        ep, mism = Episode.from_log(L, env, upto=0, resolve=False)
        bad = []; n = 0
        for r in (x for x in L if x["type"] == "decision"):
            o = r["outcome"]
            if r.get("reply") is None: break
            n += 1
            rb = build_messages(ep, r["context"].get("k_used"))
            if context_record(rb)["hash"] != r["context"]["hash"]:
                bad.append(r["t"])
                if shown < 3 and r["context"].get("messages"):
                    shown += 1
                    A = "\n".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in r["context"]["messages"]).split("\n")
                    B = "\n".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in rb).split("\n")
                    print("   t", r["t"], [x[:220] for x in difflib.unified_diff(A, B, lineterm="", n=0)][:12])
            ep.step_reply(r["reply"], context=r.get("context"), actor=r.get("actor"), _oracle={"kind": o["kind"], "node": r["node"]})
        print(f.split("/")[-1], "requests", n, "differ", len(bad), bad[:10])
