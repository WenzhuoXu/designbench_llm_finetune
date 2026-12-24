"""rs16_pool.py OUT_POOL FIXED_27B T4NEW_DIR|- ENUM_DIR ... (plain python, stored files): stage 16's pool from the entries (entries0.jsonl)
and their installed values (value_have.jsonl, value_out*.jsonl) of every ENUM_DIR.

pool.jsonl      one line per state with >= 1 entry of G > 0 and D = 0: the state (log under states/, upto, calls, remaining, sv, cell) and
                "targets" = its entries {k, G, R, target, L, writer, srcs, forced}; Bar(state, k) = highest G among the entries of one k
fixed_new.jsonl the design0 start of every board of the complete rounds (T4NEW_DIR/run/rounds.json, episode logs ep/): improve when design0
                is feasible, else repair; the plain prompt before the first decision
fixed_27b.jsonl stage 14's file unchanged
POOL_REPORT.md / pool_report.json   entries by cell x k x source, problems, bar median by k, entries per problem, k against chain turns
POOL_SHA1.txt over the files, STATES_SHA1.txt over states/."""
import collections
import hashlib
import json
import os
import shutil
import statistics as st
import sys

H = {"T4|improve": 4, "T4|repair": 4, "T1pub|improve": 4, "T1pub|repair": 6}


def lines(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.endswith("\n")] if os.path.exists(p) else []


def quart(v):
    v = sorted(v)
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))]                 # noqa: E731
    return f"{v[0]} / {q(.25)} / {q(.5)} / {q(.75)} / {v[-1]}"


def main():
    out, f27, new = sys.argv[1:4]
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp + "/states")
    ents, logs, rows, why = {}, {}, [], collections.Counter()
    for en in sys.argv[4:]:
        val = {}
        for f in sorted(x for x in os.listdir(en) if x == "value_have.jsonl" or (x.startswith("value_out") and x.endswith(".jsonl"))):
            for r in lines(f"{en}/{f}"):
                if r["id"] not in val or "error" in val[r["id"]]:
                    val[r["id"]] = r
        for e in lines(en + "/entries0.jsonl"):
            c, v = e["cell"], val.get(e["id"])
            if v is None:
                why[f"{c} | not valued"] += 1
            elif "error" in v or v.get("werr") or v.get("G") is None:
                why[f"{c} | value error"] += 1
            elif not v["G"] > 0:
                why[f"{c} | G = 0"] += 1
            elif abs(v["D"] or 0.0) > 1e-12:
                why[f"{c} | D < 0"] += 1
            elif e["k"] > int(v["remaining"]):
                why[f"{c} | k over the calls left"] += 1
            else:
                if e["state"] not in ents:
                    if e["log"] not in logs:
                        logs[e["log"]] = "states/" + hashlib.md5(e["log"].encode()).hexdigest()[:20] + ".jsonl"
                        shutil.copyfile(e["log"], f"{tmp}/{logs[e['log']]}")
                    fam, ph = c.split("|")
                    ents[e["state"]] = {"prefix_id": e["state"], "source": "teacher", "family": v["pfamily"], "family_id": fam, "problem_id": e["pid"],
                                        "group_id": v.get("group_id"), "log": logs[e["log"]], "upto": int(e["upto0"]), "calls": v["calls"],
                                        "remaining": v["remaining"], "phase": ph, "stratum": f"{c}|sgo", "cell": c, "H": H[c], "R_T": 0.0, "D_T": 0.0,
                                        "sv": v.get("sv"), "s_P": None, "tree_src": e["src"], "k_used": None, "cls": None, "targets": []}
                w = "flash" if e["src"].startswith("flash") else "27b"
                ents[e["state"]]["targets"].append({"k": e["k"], "G": float(v["G"]), "R": float(v["R"]), "target": e["target"], "L": e["L"], "writer": w,
                                                    "srcs": e["srcs"], "forced": e["forced"], "action": e["action"]})
                why[f"{c} | in the pool"] += 1
                rows.append((c, e["k"], e["src"], e["pid"], e["state"], float(v["G"]), e["forced"], e["k"] > e["L"]))
    with open(tmp + "/pool.jsonl", "w") as f:
        for s in sorted(ents):
            ents[s]["targets"].sort(key=lambda t: (t["k"], -t["G"], t["target"]))
            f.write(json.dumps(ents[s]) + "\n")
    shutil.copyfile(f27, tmp + "/fixed_27b.jsonl")
    fx, rounds = [], {}
    if new != "-":
        rounds = json.load(open(new + "/run/rounds.json"))
        for b in (b for r in rounds["boards"] for b in r):
            p = f"{new}/run/ep/{b}.jsonl"
            rs = lines(p)
            h, d0 = rs[0], next(r for r in rs if r["type"] == "supplied")
            assert h["split"] == "train" and h["problem_id"] == b, p
            fn = "states/" + hashlib.md5(p.encode()).hexdigest()[:20] + ".jsonl"
            shutil.copyfile(p, f"{tmp}/{fn}")
            ph = "improve" if d0["node"]["result"]["feasible"] else "repair"
            fx.append({"prefix_id": hashlib.md5(("t4new0|" + b).encode()).hexdigest()[:16], "source": "initial", "family": "T4", "family_id": "T4",
                       "problem_id": b, "group_id": h["problem"]["group_id"], "log": fn, "upto": 0, "calls": 0, "remaining": int(h["budget_B"]), "phase": ph,
                       "stratum": f"T4|{ph}|c0", "s_P": None, "k_used": None, "pool_source": "t4new"})
    with open(tmp + "/fixed_new.jsonl", "w") as f:
        for e in fx:
            f.write(json.dumps(e) + "\n")
    # ── report ──
    L, rep = ["# rev16 pool report", ""], {"counts": dict(sorted(why.items())), "complete_rounds": rounds.get("complete_rounds", 0), "fixed_new": len(fx)}
    srcs = sorted({r[2] for r in rows})
    L += ["Entries (state, k, target) with G > 0 and D = 0, by cell, k and source of the stored chain:", "",
          "| cell | k | " + " | ".join(srcs) + " | entries | (state, k) starts | problems | bar median | bar quartiles | k > chain turns | with a budget-ended turn |",
          "|" + "---|" * (len(srcs) + 9)]
    for c in H:
        for k in list(range(1, H[c] + 1)) + ["all"]:
            x = [r for r in rows if r[0] == c and k in (r[1], "all")]
            if not x:
                continue
            bar = {}
            for r in x:
                bar[(r[4], r[1])] = max(r[5], bar.get((r[4], r[1]), 0.0))
            b = sorted(bar.values())
            n = collections.Counter(r[2] for r in x)
            L.append(f"| {c} | {k} | " + " | ".join(str(n[s]) for s in srcs) + f" | {len(x)} | {len(bar)} | {len({r[3] for r in x})} | {st.median(b):.4f} | "
                     f"{b[int(.25 * len(b))]:.4f} to {b[int(.75 * len(b))]:.4f} | {sum(r[7] for r in x)} | {sum(r[6] for r in x)} |")
    L += ["", "Entries per problem, min / quartile / median / quartile / max:", "", "| cell | problems | entries a problem | (state, k) starts a problem |", "|---|---|---|---|"]
    for c in H:
        x = [r for r in rows if r[0] == c]
        if x:
            e = collections.Counter(r[3] for r in x)
            s = collections.Counter(p for p, _s, _k in {(r[3], r[4], r[1]) for r in x})
            L.append(f"| {c} | {len(e)} | {quart(e.values())} | {quart(s.values())} |")
            rep[f"per_problem {c}"] = dict(sorted(e.items()))
    L += ["", "Entries before and after their values:", ""] + [f"- {k}: {v}" for k, v in sorted(why.items())]
    L += ["", f"New T4 boards: {rounds.get('complete_rounds', 0)} complete rounds, {len(fx)} design0 starts in fixed_new.jsonl."]
    open(tmp + "/POOL_REPORT.md", "w").write("\n".join(L) + "\n")
    json.dump(rep, open(tmp + "/pool_report.json", "w"), indent=1)
    assert os.system(f"cd {tmp} && sha1sum pool.jsonl fixed_27b.jsonl fixed_new.jsonl POOL_REPORT.md pool_report.json > POOL_SHA1.txt && "
                     "find states -type f | sort | xargs cat | sha1sum | cut -c1-40 > STATES_SHA1.txt") == 0
    os.rename(tmp, out)
    print("\n".join(L))


main()
