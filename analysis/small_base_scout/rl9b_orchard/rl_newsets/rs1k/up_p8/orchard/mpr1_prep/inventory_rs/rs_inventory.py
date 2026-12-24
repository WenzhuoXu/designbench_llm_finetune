"""rs_inventory.py POOL_ENUM_PY POOL_MPR1_JSONL VIS_SPANS OUT_DIR WORKERS PROBLEMS_JSON KIT SPEC ... (solver bundle's python, CPU, through
env.sh with MPR1_SCRIPT): reverse-start entries of the stored chains without the think cap and without the natural-close filter.
Counts only, stored files only: no solver, no finisher, no model; a value that is in no cache is counted, never computed.

Chains    pool_enum.py's own (its tree() and flash() are run unchanged: same sources, problems and target designs), before any of its
          per-turn filters.
Start     the state before a chain turn. Its phase is the state's: repair while no design is feasible.
Entry     (state, k): k = counted calls of the stored log from the state to the chain's paying turn, both ends of the log's own order
          (calls spent on other branches in between count). No horizon is applied.
Paying turn, first chain turn at or after the start with
  repair (T4, T1pub)  the log's first raw-feasible design; gain = the stored crossing value w(call) q_join
  T4|improve          the turn's class has a finished value below the start tree's value by more than that finish's residual (round-off below 0 read as 0)
                      (sgo_value: class value = min of the finish of the class's first feasible design and its raw costs);
                      gain = U(v) - U(sv), U(F) = -ln(max(0, F) + o_board)
  T1pub|improve       the turn is the raw incumbent, above the start's, and its one-pass finished value is above the start
                      incumbent's; the first action of the entry passes the installed gate (SET_M or >= 2 (verb, target) pairs);
                      gain = the difference / s
Clean     the log restores without a mismatch (Episode.from_log, resolve=False) and, on T4|improve, D = 0 at the paying turn.
bar       the highest gain among the chains sharing (state, k).
"""
import collections
import json
import math
import os
import re
import sys
from multiprocessing import Pool

ENUM, POOLF, SPANS, OUT, NW = sys.argv[1:6]
REST = sys.argv[6:]
M = os.path.dirname(os.path.dirname(os.path.abspath(ENUM)))
CACHE = [M + "/cache"]
sys.path.insert(0, os.path.dirname(os.path.abspath(ENUM)))
sys.argv = [ENUM, OUT] + REST
NS = {"__file__": ENUM, "__name__": "pool_enum"}
exec(compile(open(ENUM, encoding="utf-8").read().rsplit("\nmain()", 1)[0], ENUM, "exec"), NS)
S = NS["S"]
CALL = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(([^()]*)\)")
JOBS = []


def collect(src, path, fam, pid, nodes, base, targets, win, caches, lab):
    JOBS.append((src, path, fam, pid, sorted(base), list(targets), {v["dec"]["t"] for v in nodes.values() if v["dec"] is not None and v["dec"].get("rev") is False}))


NS["add"] = collect


def gate(action):
    c = CALL.findall(str(action or ""))
    return any(v == "SET_M" for v, _ in c) or len({(v, a.split(",")[0].strip() if a else "") for v, a in c}) >= 2


def work(job):
    src, path, fam, pid, base, targets, rev = job
    base = set(base)
    out, n = [], collections.Counter()
    try:
        from dopt.episode import Episode
        from dopt.families import make_env
        from dopt.replay import read_log
        from dopt_rl import sgo_value as SV, t1tree, t4val
        recs = [dict(r) for r in read_log(path)[0]]
        ep, mism = Episode.from_log(recs, make_env(recs[0]["problem"]["family"]), resolve=False)
        if mism:
            return job[:4], out, {"log does not restore": 1}
        head, nodes, dec = NS["load"](path)
    except Exception as e:                                        # noqa: BLE001
        return job[:4], out, {"log error: " + repr(e)[:120]: 1}
    t_of = lambda i: -1 if nodes[i]["dec"] is None else nodes[i]["dec"]["t"]        # noqa: E731
    F = sorted((i for i in nodes if S.feas(nodes[i]["n"])), key=lambda i: (t_of(i), i))
    obj = {i: float(nodes[i]["n"]["result"]["objective"]) for i in F}
    ff = NS["first_feasible"](nodes) if not any(t_of(i) < 0 for i in F) else None
    K = {i: S.cls("T4", nodes[i]["n"]["design"]) for i in F} if fam == "T4" else {}
    o_b = t4val.board_offset(ep.env) if fam == "T4" else None

    def classes(before):                                         # class -> (value, residual) of the designs made before turn `before`
        v = {}
        for i in F:
            if t_of(i) >= before:
                continue
            k = K[i]
            if k not in v:
                f = S.fin(CACHE, pid, nodes[i]["n"]["key"])
                if f is None:
                    v[k] = None
                    continue
                h = f.get("objective")
                v[k] = [obj[i] if h is None else min(float(h), obj[i]), max(0.0, float(f.get("residual") or 0.0))]
            elif v[k] is not None:
                v[k][0] = min(v[k][0], obj[i])
        return v

    def inc(before, mx):
        c = [i for i in F if t_of(i) < before]
        return min(c, key=lambda i: (-obj[i] if mx else obj[i], i)) if c else None

    seen = set()
    for d in targets:
        c = S.chain(nodes, d, base)
        if not c or any(nodes[i]["dec"] is None for i in c):
            n["chain without own turns"] += 1
            continue
        c = sorted(c, key=t_of)
        for a, i in enumerate(c):
            x = nodes[i]["dec"]
            cell = f"{fam}|{'improve' if x['imp'] else 'repair'}"
            pay = g = None
            if not x["imp"]:
                if d != ff:
                    continue
                pay = d
                g = SV.BC.w_call(int(nodes[d]["n"].get("call") or x["k0"])) * float(t1tree.q_join(ep.problem, obj[d]))
            elif d == ff:
                continue
            elif fam == "T4":
                st = classes(x["t"])
                if any(v is None for v in st.values()):
                    n[cell + " | start value not cached"] += 1
                    continue
                sv, miss = min(v[0] for v in st.values()), False
                for j in c[a:]:
                    if j not in obj:
                        continue
                    v = classes(t_of(j) + 1).get(K[j])
                    if v is None:
                        miss = True
                        continue
                    if sv - v[0] > v[1]:
                        pay, val = j, v[0]
                        break
                if pay is None:
                    n[cell + (" | no paying turn, a finish not cached" if miss else " | no paying turn")] += 1
                    continue
                g = math.log(max(0.0, sv) + o_b) - math.log(max(0.0, val) + o_b)
                i0, ie = inc(x["t"], False), inc(t_of(pay) + 1, False)
                if K[i0] != K[ie]:
                    end = classes(t_of(pay) + 1)[K[ie]]
                    if end is None:
                        n[cell + " | D not cached"] += 1
                        continue
                    if end[0] - st[K[i0]][0] > end[1]:
                        n[cell + " | D < 0 at the paying turn"] += 1
                        continue
            else:
                if not gate(x["action"]):
                    n[cell + " | first action outside the gate"] += 1
                    continue
                i0 = inc(x["t"], True)
                a0, miss = S.o1(CACHE, pid, nodes[i0]["n"]), False
                if a0 is None:
                    n[cell + " | start value not cached"] += 1
                    continue
                for j in c[a:]:
                    if j not in obj or inc(t_of(j) + 1, True) != j or not obj[j] > obj[i0]:
                        continue
                    v = S.o1(CACHE, pid, nodes[j]["n"])
                    if v is None:
                        miss = True
                        continue
                    if v - a0 > 0:
                        s = SV.s_table()["s"].get(pid) or obj[F[0]]
                        pay, g = j, (v - a0) / float(s)
                        break
                if pay is None:
                    n[cell + (" | no paying turn, a finished value not cached" if miss else " | no paying turn")] += 1
                    continue
            if not (g is not None and g > 0):
                n[cell + " | gain 0"] += 1
                continue
            tt = [nodes[j]["dec"] for j in c[a:c.index(pay) + 1]]
            k = nodes[pay]["dec"]["k1"] - x["k0"]
            key = (x["state"], k, pay)
            if key in seen:
                continue
            seen.add(key)
            cap = NS["CAP"]
            out.append({"cell": cell, "state": x["state"], "k": int(k), "L": len(tt), "g": float(g), "pid": pid, "src": src, "at": int(x["k0"]),
                        "log": path, "upto": x["t"], "win": max(1, 40 - int(x["k0"])), "forced": sum(not y["closed"] for y in tt),
                        "over": sum(bool(y["closed"] and float(y["think"] or 0) > cap[f"{fam}|{'improve' if y['imp'] else 'repair'}"]) for y in tt),
                        "rev": sum(y["t"] in rev for y in tt), "nacc": sum(not y["acc"] for y in tt)})
    return job[:4], out, dict(n)


def main():
    for sp in REST[2:]:
        kind, rest = sp.split(":", 1)
        name, spec = rest.split("=", 1)
        if kind == "tree":
            NS["tree"](name, spec)
        else:
            NS["flash"](name, spec, "T4" if kind == "flash_t4" else "T1pub")
        print(name, dict(NS["N"][name]), "logs", len(JOBS), flush=True)
    rows, why = [], collections.Counter()
    with Pool(int(NW)) as p:
        for n, (h, o, w) in enumerate(p.imap_unordered(work, JOBS, chunksize=4)):
            rows += o
            why.update(w)
            if (n + 1) % 500 == 0:
                print(n + 1, "of", len(JOBS), "logs,", len(rows), "chain starts", flush=True)
    E = {}
    for r in rows:
        e = E.setdefault((r["state"], r["k"]), {"cell": r["cell"], "state": r["state"], "k": r["k"], "pid": r["pid"], "at": r["at"], "log": r["log"],
                                                "upto": r["upto"], "bar": -1.0, "src": set(), "sets": set(), "chains": 0, "in_cap": False})
        assert e["cell"] == r["cell"] and e["pid"] == r["pid"], r
        e["bar"] = max(e["bar"], r["g"])
        e["src"].add("Flash" if r["src"].startswith("flash") else "27B")
        e["sets"].add(r["src"])
        e["chains"] += 1
        e["in_cap"] |= r["forced"] == 0 and r["over"] == 0
    pool = [json.loads(l) for l in open(POOLF, encoding="utf-8")]
    span = json.load(open(SPANS))                                # gid -> counted calls of the pool chain's window
    ps = {e["prefix_id"] for e in pool}
    pk = {(e["prefix_id"], int(span[g["gid"]])) for e in pool for g in e["chain"] if g["gid"] in span}
    os.makedirs(OUT, exist_ok=True)
    with open(OUT + "/entries.jsonl", "w") as f:
        for e in E.values():
            e["src"] = "+".join(sorted(e["src"]))
            e["sets"] = sorted(e["sets"])
            e["state_in_pool"], e["entry_in_pool"] = e["state"] in ps, (e["state"], e["k"]) in pk
            f.write(json.dumps(e) + "\n")
    B = ("1", "2", "3", "4", "5", "6", "7-10", "11+")
    b = lambda k: str(k) if k <= 6 else "7-10" if k <= 10 else "11+"                  # noqa: E731
    L = ["# Reverse-start entries of the stored chains, no think cap, no natural-close filter", "",
         f"{len(JOBS)} logs, {len(rows)} chain starts, {len(E)} distinct (state, k) entries on {len({e['state'] for e in E.values()})} states.", "",
         "| cell | source | " + " | ".join("k " + x for x in B) + " | entries | states | problems | state in capped pool | same (state, k) in capped pool | every turn inside the cap |",
         "|---|---|" + "---|" * (len(B) + 6)]
    for c in ("T4|improve", "T4|repair", "T1pub|repair", "T1pub|improve"):
        for s in ("27B", "Flash", "27B+Flash", "all"):
            x = [e for e in E.values() if e["cell"] == c and (s == "all" or e["src"] == s)]
            if not x:
                continue
            h = collections.Counter(b(e["k"]) for e in x)
            L.append(f"| {c.replace('|', ' ')} | {s} | " + " | ".join(str(h[q]) for q in B) + f" | {len(x)} | {len({e['state'] for e in x})} | {len({e['pid'] for e in x})} | "
                     f"{sum(e['state_in_pool'] for e in x)} | {sum(e['entry_in_pool'] for e in x)} | {sum(e['in_cap'] for e in x)} |")
    L += ["", "Problems per k:", "", "| cell | " + " | ".join("k " + x for x in B) + " |", "|---|" + "---|" * len(B)]
    for c in ("T4|improve", "T4|repair", "T1pub|repair", "T1pub|improve"):
        L.append(f"| {c.replace('|', ' ')} | " + " | ".join(str(len({e["pid"] for e in E.values() if e["cell"] == c and b(e["k"]) == q})) for q in B) + " |")
    L += ["", "Same (state, k) in the capped pool, per k:", "", "| cell | " + " | ".join("k " + x for x in B) + " |", "|---|" + "---|" * len(B)]
    for c in ("T4|improve", "T4|repair", "T1pub|repair", "T1pub|improve"):
        L.append(f"| {c.replace('|', ' ')} | " + " | ".join(str(sum(e["entry_in_pool"] for e in E.values() if e["cell"] == c and b(e["k"]) == q)) for q in B) + " |")
    sc = collections.Counter((e["cell"], s) for e in E.values() for s in e["sets"])
    ss = sorted({k[1] for k in sc})
    L += ["", "Entries per source set (an entry in two sets counts in both):", "", "| cell | " + " | ".join(ss) + " |", "|---|" + "---|" * len(ss)]
    for c in ("T4|improve", "T4|repair", "T1pub|repair", "T1pub|improve"):
        L.append(f"| {c.replace('|', ' ')} | " + " | ".join(str(sc[(c, s)]) for s in ss) + " |")
    L += ["", "Median bar per k (trained units):", "", "| cell | " + " | ".join("k " + x for x in B) + " |", "|---|" + "---|" * len(B)]
    for c in ("T4|improve", "T4|repair", "T1pub|repair", "T1pub|improve"):
        q_ = []
        for q in B:
            v = sorted(e["bar"] for e in E.values() if e["cell"] == c and b(e["k"]) == q)
            q_.append("-" if not v else "%.3f" % ((v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2))
        L.append(f"| {c.replace('|', ' ')} | " + " | ".join(q_) + " |")
    L += ["", "Chain starts that gave no entry:", ""] + [f"- {k}: {v}" for k, v in sorted(why.items())]
    rv = collections.Counter(r["cell"] for r in rows if r["rev"])
    L += ["", f"Chain starts through a Flash turn whose reply was written on a state that differs on the current T4 solver (kept: the entry uses the re-solved state): {dict(rv)}"]
    L += ["", f"Chain starts through a turn the harness marked not accepted (kept: the turn was played): {dict(collections.Counter(r['cell'] for r in rows if r['nacc']))}"]
    open(OUT + "/INVENTORY.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
