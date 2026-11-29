"""S0a read of an api1 episodes file (second scorer beside api1.summary, written apart: it recounts from the turn
records, never from the episode's calls_to_feasible): feasible within N charged calls (N = 5, 10, 20), the call rate
by choice (turns with at least one readable <call>), calls per turn, cached commits, refused / missing commits, the
share of replies that hit the think cap, tokens per reply, and the API end reasons; per family and pooled.

usage: python s0a_report.py EPISODES.jsonl [--variants a,b] [--ns 5,10,20]
"""
import argparse
import collections
import json

ap = argparse.ArgumentParser()
ap.add_argument("episodes")
ap.add_argument("--variants", default="")
ap.add_argument("--ns", default="5,10,20")
a = ap.parse_args()
ns = [int(x) for x in a.ns.split(",")]
want = set(a.variants.split(",")) if a.variants else None
fam = collections.defaultdict(collections.Counter)
ends = collections.defaultdict(collections.Counter)
mismatch = 0
for line in open(a.episodes, encoding="utf-8"):
    r = json.loads(line)
    ep = r["episode"]
    v = r["variant"]
    if (want and v not in want) or ep.get("feasible_start"):
        continue
    c = fam[v]
    if ep.get("crashed"):
        c["crashed"] += 1
        continue
    c["episodes"] += 1
    spent, hit = 0, None
    for t in ep["turns"]:
        k = sum(int(x.get("charged") or 0) for x in t.get("calls") or []) + int((t.get("commit") or {}).get("charged") or 0)
        spent += k
        if hit is None and t.get("feasible_after"):
            hit = spent
        reads = [x for x in t.get("calls") or [] if not x.get("parse")]
        c["turns"] += 1
        c["turns_called"] += int(bool(reads))
        c["calls_read"] += len(reads)
        c["calls_unread"] += sum(1 for x in t.get("calls") or [] if x.get("parse"))
        c["calls_refused"] += sum(1 for x in reads if x.get("refused"))
        com = t.get("commit") or {}
        c["commit_cached"] += int(bool(com.get("cached")))
        c["commit_refused"] += int(bool(com.get("refused")))
        c["commit_missing"] += int(not com.get("move"))
        c["commit_over_budget"] += int(t.get("fail") == "over_budget")
        for x in t.get("replies") or []:
            c["replies"] += 1
            c["forced"] += int(bool(x.get("think_forced")))
            c["tokens"] += int(x.get("completion_tokens") or 0)
            c["prompt_tokens"] += int(x.get("prompt_tokens") or 0)
    if hit is not None and ep.get("calls_to_feasible") != hit:
        mismatch += 1
    for n in ns:
        c["f%d" % n] += int(hit is not None and hit <= n)
    c["feasible_any"] += int(hit is not None)
    ends[v][(ep.get("api") or {}).get("end")] += 1

tot = collections.Counter()
for c in fam.values():
    tot.update(c)
hdr = ("%-10s %4s " % ("family", "eps") + " ".join("%6s" % ("f@%d" % n) for n in ns) +
       " %6s %7s %6s %6s %6s %6s %6s %7s %7s" % ("feas", "callrt", "c/turn", "cached", "refcom", "nocom", "forced",
                                                  "tok/rep", "prm/rep"))
print("# s0a_report (turn-record recount): %s" % a.episodes)
print(hdr)
for v, c in sorted(fam.items()) + [("all", tot)]:
    e, t, rp = max(1, c["episodes"]), max(1, c["turns"]), max(1, c["replies"])
    print("%-10s %4d " % (v, c["episodes"]) + " ".join("%6.3f" % (c["f%d" % n] / e) for n in ns) +
          " %6.3f %7.3f %6.2f %6.3f %6.3f %6.3f %6.3f %7.0f %7.0f" % (
              c["feasible_any"] / e, c["turns_called"] / t, c["calls_read"] / t, c["commit_cached"] / t,
              c["commit_refused"] / t, c["commit_missing"] / t, c["forced"] / rp, c["tokens"] / rp,
              c["prompt_tokens"] / rp))
print("turns %d, readable calls %d (refused %d), unreadable calls %d, crashed episodes %d, over-budget commits %d"
      % (tot["turns"], tot["calls_read"], tot["calls_refused"], tot["calls_unread"], tot["crashed"],
         tot["commit_over_budget"]))
print("ends:", {v: dict(e) for v, e in sorted(ends.items())})
print("calls_to_feasible disagreeing with the recount: %d episodes" % mismatch)
