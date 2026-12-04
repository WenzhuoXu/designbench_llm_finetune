"""MiMo arm at stop: per family decisions, outcome kinds, empty-thinking share, tool_call markup share."""
import glob, json, sys
from collections import Counter, defaultdict
d = sys.argv[1]
st = defaultdict(lambda: {"dec": 0, "kinds": Counter(), "empty_think": 0, "tool_call": 0, "think": []})
for p in glob.glob(d + "/*.jsonl*"):
    fam = p.split("/")[-1].split("_")[0]
    for l in open(p):
        r = json.loads(l)
        if r.get("type") != "decision":
            continue
        s = st[fam]
        s["dec"] += 1
        s["kinds"][r["outcome"]["kind"]] += 1
        rep = r.get("reply") or {}
        th = (rep.get("reasoning") or "").replace("<think>", "").strip()
        s["empty_think"] += th == ""
        s["tool_call"] += "<tool_call>" in (rep.get("answer") or "")
        s["think"].append(rep.get("think_tokens") or 0)
tot = {"dec": 0, "malformed": 0, "empty": 0, "tool": 0}
for f, s in sorted(st.items()):
    n = s["dec"]
    print(f, "decisions", n, dict(s["kinds"]), "empty_think %.2f" % (s["empty_think"] / n), "tool_call %.2f" % (s["tool_call"] / n),
          "think_mean %.0f" % (sum(s["think"]) / n))
    tot["dec"] += n; tot["malformed"] += s["kinds"]["malformed"]; tot["empty"] += s["empty_think"]; tot["tool"] += s["tool_call"]
print("ALL", tot)
