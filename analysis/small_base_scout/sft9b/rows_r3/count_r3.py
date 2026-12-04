"""Round-3 rows (coordinator 12-04): every eligible row of the 649-episode Flash 9B teacher set (rows_v4 rules, no cap,
9B tokenizer; rows over 65,536 tokens dropped as in rounds 1-2) plus the round-2 rows its 14 h cap left out (rows of
rows_r2/rows_T?.jsonl under 65,536 tokens that are not in rows_r2.jsonl). No cap. Table per family and the time of one
pass at the given token rate (prompt + completion tokens per wall second, measured on round 2).

python count_r3.py R3_DIR R2_DIR RATE_TOK_S OUT_PREFIX
"""
import json
import sys

MAXTOK = 65536
TRACE_SUPPLY = {"T1": 2737, "T2": 3468, "T3": 2985, "T4": 3285}      # trace supply_flash9b.json (harness session)


def ntok(r):
    return len(r["prompt_ids"]) + len(r["completion_ids"])


def main():
    d3, d2, rate, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    fams = ["T1", "T2", "T3", "T4"]
    used = set()
    for line in open("%s/rows_r2.jsonl" % d2, encoding="utf-8"):
        r = json.loads(line)
        used.add((r["episode_id"], r["j"]))
    st, keep = {}, {f: [] for f in fams}
    for f in fams:
        rep = json.load(open("%s/rows_%s.jsonl.report.json" % (d3, f)))["balance"]
        b = rep.get(f) or next(iter(rep.values()))
        s = {"supply": b["supply"], "supply_repair": b["supply_repair"], "supply_improve": b["supply_improve"],
             "trace_supply": TRACE_SUPPLY[f], "over": 0, "kept": 0, "kept_repair": 0, "kept_improve": 0,
             "overlap_r12": 0, "left_out": 0, "left_out_repair": 0, "tokens_new": 0, "tokens_left": 0, "total": []}
        for line in open("%s/rows_%s.jsonl" % (d3, f), encoding="utf-8"):
            r = json.loads(line)
            t = ntok(r)
            if t > MAXTOK:
                s["over"] += 1
                continue
            s["overlap_r12"] += (r["episode_id"], r["j"]) in used
            s["kept"] += 1
            s["kept_repair" if r["phase"] == "repair" else "kept_improve"] += 1
            s["tokens_new"] += t
            s["total"].append(t)
            keep[f].append(line)
        for line in open("%s/rows_%s.jsonl" % (d2, f), encoding="utf-8"):
            r = json.loads(line)
            t = ntok(r)
            if t > MAXTOK or (r["episode_id"], r["j"]) in used:
                continue
            s["left_out"] += 1
            s["left_out_repair"] += r["phase"] == "repair"
            s["tokens_left"] += t
            s["total"].append(t)
            keep[f].append(line)
        st[f] = s
    with open(out + ".jsonl", "w", encoding="utf-8", newline="\n") as fo:
        for f in fams:
            for line in keep[f]:
                fo.write(line if line.endswith("\n") else line + "\n")
    tot = sum(s["tokens_new"] + s["tokens_left"] for s in st.values())
    n = sum(len(v) for v in keep.values())
    hours = tot / rate / 3600
    L = ["# Round-3 rows: all eligible rows of the 649-episode Flash 9B set + the round-2 rows left out by its cap", "",
         "| family | eligible new (repair / improve) | trace supply | over 65,536 dropped | kept new (repair / improve) | left out of round 2, added (repair) | rows | tokens | total tokens p50 / p90 / max |",
         "|---|---|---|---|---|---|---|---|---|"]
    for f in fams:
        s = st[f]
        xs = sorted(s["total"]) or [0]
        q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
        L.append("| %s | %d (%d / %d) | %d | %d | %d (%d / %d) | %d (%d) | %d | %.1fM | %d / %d / %d |" % (
            f, s["supply"], s["supply_repair"], s["supply_improve"], s["trace_supply"], s["over"], s["kept"], s["kept_repair"],
            s["kept_improve"], s["left_out"], s["left_out_repair"], len(keep[f]), (s["tokens_new"] + s["tokens_left"]) / 1e6,
            q(.5), q(.9), xs[-1]))
    L += ["| all | %d | %d | %d | %d | %d | %d | %.1fM | |" % (
        sum(s["supply"] for s in st.values()), sum(TRACE_SUPPLY.values()), sum(s["over"] for s in st.values()),
        sum(s["kept"] for s in st.values()), sum(s["left_out"] for s in st.values()), n, tot / 1e6), "",
        "New rows that repeat a round-1/2 (episode, decision) key: %d. One pass: %d rows, %d optimizer steps of 16 rows, "
        "%.1fM tokens = %.1f h at %.0f tokens/s (round 2's measured wall rate)." % (
            sum(s["overlap_r12"] for s in st.values()), n, -(-n // 16), tot / 1e6, hours, rate)]
    json.dump({"families": {f: {k: v for k, v in s.items() if k != "total"} for f, s in st.items()},
               "rows": n, "steps": -(-n // 16), "tokens": tot, "rate": rate, "hours": hours},
              open(out + ".report.json", "w"), indent=1)
    open(out + ".report.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
