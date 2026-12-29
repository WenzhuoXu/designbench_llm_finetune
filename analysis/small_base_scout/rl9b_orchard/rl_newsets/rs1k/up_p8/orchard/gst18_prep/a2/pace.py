"""pace.py: prompt sizes of the stage 18 pools and the calls Part A still has to make. Reads only; prints sizes and counts."""
import glob
import json
import time

R9 = "/project/community/wxu2/dopt_b1_9b"
r = [json.loads(l) for l in open(R9 + "/pool_gst18/pool.jsonl")]
a = [x for x in r if x["family"] == "T1pub" and x["phase"] == "improve"]
for x in sorted(a, key=lambda x: -x["prompt_len"])[:3]:
    print("longest", x["prompt_len"], "calls", x["calls"], "left", x["remaining"], "k", x["k_used"], x["problem_id"])
for x in sorted(a, key=lambda x: x["remaining"])[:3]:
    print("fewest left", x["prompt_len"], "calls", x["calls"], "left", x["remaining"], "k", x["k_used"])
s = [json.loads(l) for l in open(R9 + "/pool_t1s8/pool.jsonl")]
print("T1s", len(s), "keys", list(s[0]))
for l in ("fcr1g17", "cs3"):
    left, dec, toks = [], 0, 0
    for p in glob.glob(R9 + "/t1pubo_eval/meas_%s/runs/sft/episodes_T1pub/*/*.jsonl*" % l):
        d = [json.loads(x) for x in open(p) if x.endswith("\n")]
        d = [x for x in d if isinstance(x.get("reply"), dict)]
        dec += len(d)
        toks += sum(x["reply"]["think_tokens"] + x["reply"]["answer_tokens"] for x in d)
        left.append(0 if p.endswith(".jsonl") else (d[-1].get("remaining") if d else 40))
    left.sort()
    print(time.strftime("%T"), l, "files", len(left), "finished", left.count(0), "calls left median", left[len(left) // 2], "max", left[-1], "sum", sum(left), "decisions", dec, "tokens a decision %.0f" % (toks / dec))
