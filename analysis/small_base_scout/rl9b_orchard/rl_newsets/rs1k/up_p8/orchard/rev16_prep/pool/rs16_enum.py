"""rs16_enum.py POOL_ENUM_PY CAPPED_ENUM_DIR OUT_DIR PROBLEMS_JSON KIT SPEC ... (bundle python, CPU, stored logs only): the reverse-start
entries of stage 16 (REV16_ORDER.md, Entries) before their values.

pool_enum.py's sources, problems, target designs and chains, its add() rule with these differences:
  think length   neither the cap nor the 8,000-token budget end drops a turn (no stored token is trained); an entry whose chain holds a
                 budget-ended turn is marked `forced`
  end            a chain ends at its stored target design (pool_enum also kept improve chains cut at the last turn inside the window)
  k              counted calls of the log from the state to the target design, 1 <= k <= the cell's window
Kept as installed: kind solve / archive, reply accepted, reply written on the state of the current solver, one_unknown on T1pub improve.
entries0.jsonl: one line per (state, k, target design key): {id, cell, state, k, L, pid, src, log, upto0, upto1, action, target, forced,
over, detour, cand (line of the capped cands.jsonl whose value is the same window), value source left to rs16_values.py}.
"""
import collections
import json
import os
import sys

ENUM, CAPD, OUT = sys.argv[1:4]
REST = sys.argv[4:]
sys.path.insert(0, os.path.dirname(os.path.abspath(ENUM)))
sys.argv = [ENUM, OUT] + REST
NS = {"__file__": ENUM, "__name__": "pool_enum"}
exec(compile(open(ENUM, encoding="utf-8").read().rsplit("\nmain()", 1)[0], ENUM, "exec"), NS)
S, H, CAP = NS["S"], NS["H"], NS["CAP"]
E, WHY = {}, collections.Counter()


def add(src, path, fam, pid, nodes, base, targets, win, caches, lab):
    ff = NS["first_feasible"](nodes) if not any(S.feas(v["n"]) for i, v in nodes.items() if i in base) else None
    for d in targets:
        c = S.chain(nodes, d, base)
        if not c or any(nodes[i]["dec"] is None for i in c):
            WHY["chain without own turns"] += 1
            continue
        c = sorted(c, key=lambda i: nodes[i]["dec"]["t"])
        why, forced, over = [], [], []
        for i in c:
            x = nodes[i]["dec"]
            cell = f"{fam}|{'improve' if x['imp'] else 'repair'}"
            w = None
            if x["kind"] not in ("solve", "archive"):
                w = x["kind"]
            elif x.get("rev") is False:
                w = "differs on the current solver"
            elif not x["acc"]:
                w = "not accepted"
            elif cell == "T1pub|improve" and x["npar"] == 1 and lab is not None and lab(i, c, d) == "one_unknown":
                w = "one_unknown"
            why.append(w)
            forced.append(not x["closed"])
            over.append(bool(x["closed"]) and float(x["think"] or 0) > CAP[cell])
        for a, i in enumerate(c):
            x = nodes[i]["dec"]
            cell = f"{fam}|{'improve' if x['imp'] else 'repair'}"
            if (d != ff) if not x["imp"] else (d == ff):
                continue
            k = nodes[d]["dec"]["k1"] - x["k0"]
            if k < 1 or k > H[cell]:
                WHY[f"{cell} | {'no counted call' if k < 1 else 'more calls than the window'}"] += 1
                continue
            bad = [w for w in why[a:] if w]
            if bad:
                WHY[f"{cell} | {bad[0]}"] += 1
                continue
            key = (x["state"], k, str(nodes[d]["n"]["key"]))
            e = {"cell": cell, "state": x["state"], "k": k, "L": len(c) - a, "pid": pid, "src": src, "log": path, "upto0": x["t"],
                 "upto1": nodes[d]["dec"]["t"] + 1, "action": x["action"], "target": key[2], "forced": any(forced[a:]), "over": any(over[a:]),
                 "detour": k - (len(c) - a), "imp": x["imp"]}
            if key in E:
                WHY[f"{cell} | same (state, k, target) again"] += 1
                E[key]["srcs"].add(src)
                if E[key]["forced"] and not e["forced"]:
                    E[key]["forced"] = False
                continue
            E[key] = dict(e, srcs={src})


NS["add"] = add


def main():
    for sp in REST[2:]:
        kind, rest = sp.split(":", 1)
        name, spec = rest.split("=", 1)
        if kind == "tree":
            NS["tree"](name, spec)
        else:
            NS["flash"](name, spec, "T4" if kind == "flash_t4" else "T1pub")
        print(name, dict(NS["N"][name]), "entries", len(E), flush=True)
    cap = {(c["log"], c["upto0"], c["upto1"]): i for i, c in enumerate(map(json.loads, open(CAPD + "/cands.jsonl", encoding="utf-8")))}
    os.makedirs(OUT, exist_ok=True)
    rows = sorted(E.values(), key=lambda e: (e["cell"], e["pid"], e["state"], e["k"], e["target"]))
    with open(OUT + "/entries0.jsonl.tmp", "w") as f:
        for i, e in enumerate(rows):
            e["id"], e["srcs"], e["cand"] = i, sorted(e["srcs"]), cap.get((e["log"], e["upto0"], e["upto1"]))
            f.write(json.dumps(e) + "\n")
    os.replace(OUT + "/entries0.jsonl.tmp", OUT + "/entries0.jsonl")
    T = collections.Counter()
    for e in rows:
        T[f"{e['cell']} k{e['k']}"] += 1
        T[f"{e['cell']} k{e['k']} states {len(set())}"] += 0
    print(json.dumps({k: v for k, v in sorted(T.items()) if v}, indent=1))
    for c in H:
        x = [e for e in rows if e["cell"] == c]
        print(c, "entries", len(x), "states", len({e["state"] for e in x}), "problems", len({e["pid"] for e in x}), "valued in the capped pool",
              sum(e["cand"] is not None for e in x), "forced", sum(e["forced"] for e in x), "over", sum(e["over"] for e in x),
              "k > chain turns", sum(e["detour"] > 0 for e in x), "k < chain turns", sum(e["detour"] < 0 for e in x))
    print(json.dumps(dict(sorted(WHY.items())), indent=1))


main()
