"""bank.py OUT WORKERS: the solves stage 18 needs before its first update, on lab27/t1ope/stack through harness_t1opw. One writer (this process), resumable.
  bases    per training circuit: feasible designs the trained model proposed in the lineage's stored training episodes (b3/scan_designs.jsonl), one per
           source episode in a random order, solved until N_BASE are feasible on this stack
  start    per circuit and k: base (uniform over the confirmed ones) + k random legal edits on k different parameters; verb, device and step (new value /
           old value) of each edit drawn from the circuit's stored edits of the trained model; kept when the solve is valid and infeasible
  anchor   the designs of the T1pub improve anchors' stored episodes
Order: bases, starts of k = 1..3, anchors, starts of k = 4..6."""
import collections
import hashlib
import json
import os
import random
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from dopt.env import Edit
from dopt.families import load_env

R9 = os.environ.get("GST18_ROOT", "/project/community/wxu2/dopt_b1_9b")
OUT, NW = sys.argv[1], int(sys.argv[2])
B3 = R9 + "/gst18_prep/b3"
N_BASE, NEED = 64, {1: 48, 2: 48, 3: 48, 4: 32, 5: 32, 6: 32}
RENAME = {"HoiLee_AFFC": ("BIASCM_NMOS", "MOSFET_18_7_BIASCM_NMOS"), "Leung_DFCFC1": ("BIASCM_NMOS", "MOSFET_18_7_BIASCM_NMOS")}
P = {json.loads(l)["problem_id"][6:]: json.loads(l) for l in open(R9 + "/lab27/t1op/data/train_t1op.jsonl")}
OP = re.compile(r"(SET_W|SET_L|SET_M|SET_BIAS|SET_CC|SET_RZ|MATCH)\(([^()]*)\)")
ENV = {}


def env(c):
    if c not in ENV:
        ENV[c] = load_env(P[c])
    return ENV[c]


def solve(c, params):
    e = env(c)
    d = {"params": params}
    why = e.check_design(d)
    if why:
        return {"error": why}
    t = time.time()
    r = e.solve(d)
    return {"key": e.key(d), "result": r.to_json(), "text": e.render(r), "wall": round(time.time() - t, 1)}


def param_of(e, verb, el):
    if verb in ("SET_W", "SET_L", "SET_M"):
        return (e.dev.get(el) or {}).get(verb[-1])
    return el if el in e.kind else None


def edit_table():
    """circuit -> [(verb, element, ratio)] or (MATCH, a, b), one entry per stored accepted edit of the trained model that changed a value."""
    path = OUT + "/edits_table.json"
    if os.path.exists(path):
        return json.load(open(path))
    par = {}
    for l in open(B3 + "/scan_designs.jsonl"):
        v = json.loads(l)
        par[(v["c"], v["key"])] = v["params"]
    T, bad = collections.defaultdict(list), collections.Counter()
    for l in open(B3 + "/scan_edits.jsonl"):
        c, st, a, txt, pk, k, pf, ok = json.loads(l)
        if a != "b1_learner" or not pk or (c, pk) not in par:
            continue
        e, cur = env(c), dict(par[(c, pk)])
        for verb, args in OP.findall(txt):
            x, y = [s.strip() for s in args.split(",")][:2]
            if c in RENAME:
                x, y = (RENAME[c][1] if s == RENAME[c][0] else s for s in (x, y))
            if verb == "MATCH":
                if x in e.dev and y in e.dev:
                    T[c].append([verb, x, y])
                    e.apply_edit({"params": cur}, Edit(verb, (x, y)))
                else:
                    bad[c] += 1
                continue
            p = param_of(e, verb, x)
            if p is None:
                bad[c] += 1
                continue
            v = float(y)
            if v != cur[p]:
                T[c].append([verb, x, v / float(cur[p])])
            cur[p] = v
    print("edits per circuit", {c: len(v) for c, v in T.items()}, "names not found", dict(bad), flush=True)
    json.dump(T, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    return T


def candidate(c, k, i, bases, T):
    rng = random.Random("gst18|%s|%d|%d" % (c, k, i))
    b = rng.choice(bases)
    e, d, used, txt = env(c), {"params": dict(b["params"])}, set(), []
    for _ in range(1000):
        if len(txt) == k:
            break
        verb, x, s = rng.choice(T[c])
        if verb == "MATCH":
            ps = {q for q in e.dev[s].values() if q}
            ed = Edit(verb, (x, s))
        else:
            p = param_of(e, verb, x)
            ps, v = {p}, float(d["params"][p]) * s
            ed = Edit(verb, (x, int(round(v)) if verb == "SET_M" else float("%.4g" % v)))
        if ps & used:
            continue
        n, why = e.apply_edit({"params": dict(d["params"])}, ed)
        if n is None or n["params"] == d["params"]:
            continue
        d, used = n, used | ps
        txt.append(ed.text())
    assert len(txt) == k, (c, k, i)
    return {"base": b["key"], "edits": txt, "params": d["params"]}


def main():
    os.makedirs(OUT, exist_ok=True)
    T = edit_table()
    F = {"base": OUT + "/bases.jsonl", "start": OUT + "/starts.jsonl", "anchor": OUT + "/anchors.jsonl"}
    R = {}
    for f in F.values():
        if os.path.exists(f):
            for l in open(f):
                if l.endswith("\n"):
                    r = json.loads(l)
                    R[r["id"]] = r
    W = {k: open(f, "a") for k, f in F.items()}
    # base candidates: one design per source episode, episodes in a random order
    G = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(B3 + "/scan_designs.jsonl"):
        v = json.loads(l)
        if v["feasible"] and v["actor"] == "b1_learner":
            n = v["log"].split("/")[-1]
            g = v["stage"] + "|" + ("_".join(n.split("_")[:2]) if v["stage"] in ("tlc17", "tlc17b") else n.split("__")[0])
            G[v["c"]][g].append(v)
    BC = {}
    for c in sorted(G):
        rng = random.Random("gst18 bases|" + c)
        gs = sorted(G[c])
        rng.shuffle(gs)
        BC[c] = [rng.choice(sorted(G[c][g], key=lambda v: v["key"])) for g in gs]
    AN = [json.loads(l) for l in open(OUT + "/anchor_jobs.jsonl")]
    bases, busy, nxt = {}, {}, collections.Counter()
    t0, last = time.time(), 0

    def good(r):
        return "result" in r and r["result"].get("feasible") and not r["result"].get("failure")

    def admitted(r):
        return "result" in r and not r["result"].get("feasible") and not r["result"].get("failure")

    ST = collections.Counter()
    for r in R.values():
        if r["kind"] == "start" and admitted(r):
            ST[(r["c"], r["k"])] += 1
    BD = collections.Counter(r["c"] for r in R.values() if r["kind"] == "base" and good(r))
    fly = collections.Counter()

    def tasks(kmax_first):
        """The next job in priority order, or None."""
        for c in BC:
            if c not in bases:
                while nxt[c] < len(BC[c]) and "base|%s|%d" % (c, nxt[c]) in R:
                    nxt[c] += 1
                if BD[c] + fly[("base", c)] < N_BASE and nxt[c] < len(BC[c]):
                    i = nxt[c]
                    nxt[c] += 1
                    v = BC[c][i]
                    return {"id": "base|%s|%d" % (c, i), "kind": "base", "c": c, "i": i, "src": v["log"], "params": v["params"]}
                if fly[("base", c)] == 0 and (BD[c] >= N_BASE or nxt[c] >= len(BC[c])):
                    bases[c] = [R["base|%s|%d" % (c, i)] for i in range(len(BC[c])) if good(R.get("base|%s|%d" % (c, i), {}))][:N_BASE]
                    print(time.strftime("%T"), "bases of", c, len(bases[c]), "of", sum(1 for i in range(len(BC[c])) if "base|%s|%d" % (c, i) in R), "solved", flush=True)

        def starts(ks):
            for k in ks:
                for c in bases:
                    q = (c, k)
                    while "start|%s|%d|%d" % (c, k, nxt[q]) in R:
                        nxt[q] += 1
                    if ST[q] < NEED[k] and fly[("start",) + q] < min(4, 2 * (NEED[k] - ST[q])):
                        i = nxt[q]
                        nxt[q] += 1
                        return dict({"id": "start|%s|%d|%d" % (c, k, i), "kind": "start", "c": c, "k": k, "i": i}, **candidate(c, k, i, bases[c], T))
            return None
        j = starts((1, 2, 3))
        if j:
            return j
        while nxt["anchor"] < len(AN):
            a = AN[nxt["anchor"]]
            nxt["anchor"] += 1
            if a["id"] not in R:
                return dict(a, kind="anchor")
        return starts((4, 5, 6))

    with ProcessPoolExecutor(NW) as ex:
        while True:
            while len(busy) < NW:
                j = tasks(3)
                if j is None:
                    break
                fly[("base", j["c"]) if j["kind"] == "base" else ("start", j["c"], j["k"]) if j["kind"] == "start" else "anchor"] += 1
                busy[ex.submit(solve, j["c"], j["params"])] = j
            if not busy:
                break
            done, _ = wait(list(busy), return_when=FIRST_COMPLETED)
            for f in done:
                j = busy.pop(f)
                r = dict(j, **f.result())
                fly[("base", j["c"]) if j["kind"] == "base" else ("start", j["c"], j["k"]) if j["kind"] == "start" else "anchor"] -= 1
                W[j["kind"]].write(json.dumps(r) + "\n")
                W[j["kind"]].flush()
                R[r["id"]] = r
                BD[j["c"]] += int(j["kind"] == "base" and bool(good(r)))
                if j["kind"] == "start" and admitted(r):
                    ST[(j["c"], j["k"])] += 1
            if time.time() - last > 300:
                last = time.time()
                n = collections.Counter(r["kind"] for r in R.values())
                print(time.strftime("%F %T"), dict(n), "bases", dict(BD), "starts by k", {k: sum(v for (c, q), v in ST.items() if q == k) for k in NEED},
                      "anchors of", len(AN), flush=True)
    print(time.strftime("%F %T"), "END", {("%s k%d" % q): v for q, v in sorted(ST.items())}, flush=True)


if __name__ == "__main__":
    main()
