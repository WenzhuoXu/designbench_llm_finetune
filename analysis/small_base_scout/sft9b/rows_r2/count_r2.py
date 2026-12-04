"""Round-2 rows (owner 12-04 10:05): every eligible row of the 200 Flash v4 train episodes under the rows_v4 rules
(dopt.cli rows, strata balance) without the 750-per-family cap, rendered with the Qwen3.5-9B tokenizer; rows over
65,536 tokens (prompt + completion) dropped as in round 1. Table per family; time estimate from round 1's measured
token rate; if over the time limit, an even per-family cap N (rows taken in the strata order of the file, after the
length drop) that fits.

python count_r2.py ROWS_DIR ROWS_9B ROUND1_WALL_S LIMIT_H OUT_PREFIX
"""
import json
import re
import sys
from collections import Counter

MAXTOK = 65536


def main():
    d, rows9b, wall1, limit_h, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    seen, tok1 = set(), 0
    for line in open(rows9b, encoding="utf-8"):
        r = json.loads(line)
        seen.add((r["episode_id"], r["j"]))
        tok1 += len(r["prompt_ids"]) + len(r["completion_ids"])
    rate = tok1 / wall1
    fams = ["T1", "T2", "T3", "T4"]
    keep = {f: [] for f in fams}
    st = {}
    for f in fams:
        rep = json.load(open("%s/rows_%s.jsonl.report.json" % (d, f)))["balance"]
        b = rep.get(f) or next(iter(rep.values()))
        s = {"supply": b["supply"], "supply_repair": b["supply_repair"], "supply_improve": b["supply_improve"],
             "over": 0, "over_repair": 0, "kept": 0, "kept_repair": 0, "kept_improve": 0, "seen": 0, "new": 0, "tokens": 0,
             "prompt": [], "total": []}
        for line in open("%s/rows_%s.jsonl" % (d, f), encoding="utf-8"):
            r = json.loads(line)
            t = len(r["prompt_ids"]) + len(r["completion_ids"])
            if t > MAXTOK:
                s["over"] += 1
                s["over_repair"] += r["phase"] == "repair"
                continue
            s["kept"] += 1
            s["kept_repair" if r["phase"] == "repair" else "kept_improve"] += 1
            k = (r["episode_id"], r["j"]) in seen
            s["seen"] += k
            s["new"] += not k
            s["tokens"] += t
            s["total"].append(t)
            keep[f].append((t, line))
        st[f] = s
    try:                                    # the supply rows_v4's build counted on trace (same episodes, replay there)
        tr = json.load(open(rows9b.rsplit("/", 1)[0] + "/src/rows_v4.jsonl.report.json"))["balance"]
        for f in fams:
            st[f]["trace_supply"] = tr.get(f, {}).get("supply")
    except Exception:
        pass
    tot = sum(s["tokens"] for s in st.values())
    hours = tot / rate / 3600
    cap = None
    if hours > limit_h:
        lo, hi = 0, max(len(v) for v in keep.values())
        while lo < hi:
            m = (lo + hi + 1) // 2
            if sum(t for f in fams for t, _ in keep[f][:m]) / rate / 3600 <= limit_h:
                lo = m
            else:
                hi = m - 1
        cap = lo
    with open(out + ".jsonl", "w", encoding="utf-8", newline="\n") as fo:
        for f in fams:
            for t, line in (keep[f] if cap is None else keep[f][:cap]):
                fo.write(line if line.endswith("\n") else line + "\n")
    L = ["# Round-2 rows: all eligible rows of the 200 Flash v4 train episodes (rows_v4 rules, no 750 cap, 9B tokenizer)", "",
         "| family | eligible (repair / improve) | eligible in rows_v4's trace build | over 65,536 tokens dropped (repair) | kept (repair / improve) | already in round 1 / new | tokens kept | total tokens p50 / p90 / max |",
         "|---|---|---|---|---|---|---|---|"]
    for f in fams:
        s = st[f]
        xs = sorted(s["total"]) or [0]
        q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
        L.append("| %s | %d (%d / %d) | %s | %d (%d) | %d (%d / %d) | %d / %d | %.1fM | %d / %d / %d |" % (
            f, s["supply"], s["supply_repair"], s["supply_improve"], s.get("trace_supply"), s["over"], s["over_repair"], s["kept"],
            s["kept_repair"], s["kept_improve"], s["seen"], s["new"], s["tokens"] / 1e6, q(.5), q(.9), xs[-1]))
    ks = sum(s["kept"] for s in st.values())
    L += ["| all | %d | | %d | %d | %d / %d | %.1fM | |" % (sum(s["supply"] for s in st.values()), sum(s["over"] for s in st.values()),
          ks, sum(s["seen"] for s in st.values()), sum(s["new"] for s in st.values()), tot / 1e6), "",
          "Round 1: %d rows, %.1fM tokens in %.0f s = %.0f tokens/s (wall, incl. load and saves). One pass over the kept rows: "
          "%.1fM tokens = %.1f h at that rate; %d optimizer steps of 16 rows." % (len(seen), tok1 / 1e6, wall1, rate, tot / 1e6, hours, -(-ks // 16))]
    if cap is not None:
        n = sum(min(cap, len(keep[f])) for f in fams)
        tt = sum(t for f in fams for t, _ in keep[f][:cap])
        L += ["", "Over %.0f h: even cap of %d rows per family (strata order: repair first, then improve, round-robin over groups and "
              "decision-index bins) -> %d rows, %.1fM tokens, %.1f h; left out per family: %s." % (
                  limit_h, cap, n, tt / 1e6, tt / rate / 3600, ", ".join("%s %d" % (f, max(0, len(keep[f]) - cap)) for f in fams))]
    json.dump({"families": {f: {k: v for k, v in s.items() if k not in ("prompt", "total")} for f, s in st.items()},
               "round1": {"rows": len(seen), "tokens": tok1, "wall_s": wall1, "rate": rate},
               "tokens": tot, "hours": hours, "cap": cap}, open(out + ".report.json", "w"), indent=1)
    open(out + ".report.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
