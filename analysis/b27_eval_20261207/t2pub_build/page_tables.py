"""Markdown tables for T2PUB_FAMILY from write_labels.py's table json. usage: python page_tables.py TABLE_JSON"""
import json, statistics, sys

t = json.load(open(sys.argv[1]))


def f(x, nd=5):
    return "–" if x is None else ("%.*f" % (nd, x))


def pct(a, b):
    return "–" if (a is None or b is None) else "%+.1f %%" % (100.0 * (a - b) / b)


for split in ("heldout", "train"):
    rows = [r for r in t if r["split"] == split]
    print("\n### %s (%d)\n" % (split, len(rows)))
    print("| Problem | Re | design0 CD | ordinary CD | better CD | better from | runs finished / run (CMA, DE) | "
          "finished runs within 1 % of better | finished-run bests: min – max | CPU-s per call mean / median / p90 | "
          "CPU-s per 40-call episode |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        fb = [b for _, b in r["finished_bests"] if b is not None]
        print("| %s | %.3g | %s | %s | %s | %s | %d / %d (%d, %d) | %s | %s | %s | %s |" % (
            r["problem_id"], r["Re"], f(r["design0"]) if r["design0_feasible"] else "infeasible",
            f(r["ordinary"]), f(r["better"]), r["better_from"] or "–", r["finished"], r["runs"],
            r["finished_by_algo"]["cma"], r["finished_by_algo"]["de"],
            "–" if r["within_1pct"] is None else "%d of %d" % (r["within_1pct"], r["finished"]),
            ("%s – %s" % (f(min(fb)), f(max(fb)))) if fb else "–",
            "%.2f / %.2f / %.2f" % (r["cpu_per_call_mean"], r["cpu_per_call_median"], r["cpu_per_call_p90"]),
            "%.0f" % r["cpu_per_40_episode"]))
    print("\nDisagreement (finished runs more than 1 % above better):")
    for r in rows:
        off = [(n, b) for n, b in r["finished_bests"] if b is not None and r["better"] and b > 1.01 * r["better"]]
        part = [(n, b, e) for n, b, e in r["partial_bests"]]
        print("- %s: %s; unfinished at the cut: %s" % (
            r["problem_id"], ", ".join("%s %s (%s)" % (n, f(b), pct(b, r["better"])) for n, b in off) or "none",
            ", ".join("%s %s at %s calls" % (n, f(b), e) for n, b, e in part) or "none"))
cpu = [r["cpu_per_call_mean"] for r in t]
calls = sum(r["calls"] for r in t)
print("\nall: calls %d, CPU-s per call (calls-weighted) %.3f" % (
    calls, sum(r["cpu_per_call_mean"] * r["calls"] for r in t) / calls))
