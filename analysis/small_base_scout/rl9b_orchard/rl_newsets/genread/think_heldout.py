"""Think budget reached and think tokens per decision on stored held-out episodes, split by decisions before / after the
episode's first feasible design (reads only). usage: think_heldout.py LABEL=GLOB ..."""
import glob, json, os, sys
q = lambda v, p: (sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan"))
def read(pat):
    R = []; ne = 0; tb = set()
    for f in sorted(glob.glob(pat)):
        if f.endswith(".partial"):
            continue
        L = [json.loads(l) for l in open(f)]
        h = L[0]; ne += 1; tb.add(h.get("think_budget_tokens"))
        have = (h.get("problem") or {}).get("start") != "repair"
        for r in L:
            if r.get("type") != "decision":
                continue
            rp = r["reply"]; o = r.get("outcome") or {}
            R.append({"ep": f, "after": have, "end": rp.get("think_end"), "th": int(rp.get("think_tokens") or 0),
                      "an": int(rp.get("answer_tokens") or 0), "p": int(rp.get("prompt_tokens") or 0),
                      "kind": o.get("kind"), "start": (h.get("problem") or {}).get("start"), "pid": h.get("problem_id")})
            res = ((r.get("node") or {}).get("result") or {})
            if res.get("feasible"):
                have = True
    return R, ne, tb
def line(name, X):
    n = max(1, len(X)); th = [x["th"] for x in X]; cl = [x["th"] for x in X if x["end"] == "closed"]
    kinds = {}
    for x in X:
        kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
    print("  %-34s decisions %4d | budget %.3f (%d) | think tok/dec mean %.0f med %.0f p90 %.0f | mean when closed %.0f | prompt %.0f answer %.0f | kinds %s" % (
        name, len(X), sum(x["end"] == "budget" for x in X) / n, sum(x["end"] == "budget" for x in X), sum(th) / n, q(th, .5), q(th, .9),
        sum(cl) / max(1, len(cl)), sum(x["p"] for x in X) / n, sum(x["an"] for x in X) / n, dict(sorted(kinds.items(), key=lambda kv: str(kv[0])))))
for a in sys.argv[1:]:
    lab, pat = a.split("=", 1)
    R, ne, tb = read(pat)
    print("== %s: %d episodes, think budgets %s, %s" % (lab, ne, sorted(tb), pat))
    line("all", R)
    line("before the first feasible design", [x for x in R if not x["after"]])
    line("after", [x for x in R if x["after"]])
    line("repair-start problems, all", [x for x in R if x["start"] == "repair"])
    line("feasible-start problems, all", [x for x in R if x["start"] != "repair"])
    eps = {}
    for x in R:
        eps.setdefault(x["ep"], []).append(x["end"] == "budget")
    print("  episodes with >= 1 budget end: %d of %d; per-problem budget share: %s" % (
        sum(1 for v in eps.values() if any(v)), len(eps),
        " ".join("%s %.2f" % (p[-4:], sum(x["end"] == "budget" for x in R if x["pid"] == p) / max(1, sum(1 for x in R if x["pid"] == p))) for p in sorted(set(x["pid"] for x in R)))))
