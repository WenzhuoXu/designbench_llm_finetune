"""cs4_select.py OUT (through cs4_env.sh; stored files only): the paths of cs4's own and teacher rows (STAGE16_CS4_RESOLUTION.md; coordinator 12-26).

Paths      own: every plain-prompt 9B session, archived (cs4_value.py) or fresh (coll/values.jsonl), up to its earliest qualifying hand-off (repair: the
           first raw-feasible design; improve: installed value above the start's, no incumbent regression; T2pub: one clean reply); at a chain state of
           the pool only the paths that reach the stored return of that state at a horizon covering their calls.
           teacher (27B, Flash): the pool's own entries; at most one, only at a chain state whose collected own siblings (at least one group of eight)
           all miss the stored return, the entry with the highest return first.
Turns      every turn from the state through hand-off: natural close, answer finished, parsed, executed, converged, no revisit, every checkable
           arithmetic identity correct (cs4_arith.check). Rows = the ancestor path of the hand-off design (prerequisite moves included).
Per state  at most two paths: highest value first, equal value: shorter thought first; T2pub: shorter thought.
OUT/paths.jsonl, OUT/select_report.json.
"""
import collections
import glob
import json
import multiprocessing as mp
import os
import sys

from cs4_arith import check

R9 = "/project/community/wxu2/dopt_b1_9b"
CS = R9 + "/cs4"
POOL = R9 + "/cs4_chainpool"
ENUMS = (R9 + "/rev16_build/enum", R9 + "/rev16_build/enum_t4new")
MAXP = 2


def reply_of(r):
    p = r.get("reply") or {}
    if "draws" in p:
        p = (p["draws"] or [{}])[r.get("executed_draw") or 0]
    return p


def walk(c):
    """The path's turns: why it fails, else the ancestor turns and the thought length."""
    try:
        recs = [json.loads(l) for l in open(c["log"], encoding="utf-8")]
        H = recs[0]
        assert H["type"] == "header" and H["problem"].get("split") == "train", "split"
        D = [r for r in recs if r["type"] == "decision"][:c["upto1"]]
        own, think, na = D[c["upto0"]:], 0, 0
        if not own:
            return dict(c, fail="no turn")
        for r in own:
            p, o = reply_of(r), r["outcome"]
            if p.get("forced_close") or p.get("think_end") not in ("closed", None) or not (p.get("reasoning") or "").strip():
                return dict(c, fail="think not closed by itself")
            if p.get("finish_reason") not in ("stop", None):
                return dict(c, fail="answer cut")
            if o["kind"] not in ("solve", "archive"):
                return dict(c, fail=o["kind"])
            if "draws" in (r.get("reply") or {}) and not r.get("accepted"):
                return dict(c, fail="draw not accepted")
            n, bad = check(p["reasoning"] + "\n" + (r.get("shown") or ""))
            na += n
            if bad:
                return dict(c, fail="arithmetic", bad=bad[:3])
            think += int(p.get("think_tokens") or 0) or len(p["reasoning"]) // 3
        node = {}
        for r in recs:
            n = r.get("node")
            if n:
                node[n["id"]] = (n["parent"], r["t"] if r["type"] == "decision" else None)
        i, t = own[-1]["node"]["id"], []
        while i is not None and node[i][1] is not None and node[i][1] >= c["upto0"]:
            t.append(node[i][1])
            i = node[i][0]
        return dict(c, turns=sorted(t), n_turns=len(own), think=think, identities=na, problem_id=H["problem"]["problem_id"], epstate=[(H.get("branch") or {}).get("from_episode"), (H.get("branch") or {}).get("at_decision")])
    except Exception as e:                                              # noqa: BLE001
        return dict(c, fail="error " + repr(e)[:120])


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    plan = {v["vid"]: v for v in map(json.loads, open(CS + "/plan.jsonl"))}
    st = collections.defaultdict(collections.Counter)
    own = []
    sibs = collections.Counter()                                        # chain state -> own sessions collected there
    # chain states by (episode, decision)
    pool, ep, byep = {}, {}, {}
    for l in open(POOL + "/pool.jsonl"):
        e = json.loads(l)
        p = f"{POOL}/{e['log']}"
        if p not in ep:
            ep[p] = json.loads(open(p, encoding="utf-8").readline())["episode_id"]
        pool[e["prefix_id"]] = e
        byep[(ep[p], int(e["upto"]))] = e["prefix_id"]
    for l in open(CS + "/corpus/arch_scan.jsonl"):
        o = json.loads(l)
        if "error" not in o and o["plain"]:
            st[f"{o['family_id']}|{o['phase']}"]["archived sessions"] += 1
            x = byep.get(tuple(o["state"]))
            sibs[x] += x is not None
    scan = {}
    for l in open(CS + "/corpus/arch_scan.jsonl"):
        o = json.loads(l)
        if o.get("first_feas") is not None and o["plain"]:
            scan[o["log"]] = (f"{o['family_id']}|{o['phase']}", o["state"], o["upto0"], o["run"], o["ckpt"])
    for l in [x for p in sorted(glob.glob(CS + "/corpus/arch_values*.jsonl")) for x in open(p) if x.endswith("\n")]:
        r = json.loads(l)
        if r.get("upto1") is None:
            continue
        cell, s, u0, run, ck = scan[r["log"]]
        cs = byep.get(tuple(s))
        if cs and not r.get("bar"):
            st[cell]["own paths under the stored return"] += 1
            continue
        own.append(dict(cell=cell, state=cs or f"{s[0]}@{s[1]}", chain=bool(cs), log=r["log"], upto0=u0, upto1=r["upto1"], G=r["G"], writer="9b", src="archive:" + run, ckpt=f"{run} {ck[0]}"))
    first = {}
    for l in open(CS + "/coll/values.jsonl"):
        r = json.loads(l)
        v = plan[r["vid"]]
        st[v["cell"]]["fresh sessions"] += 1
        if v["log"] not in first:
            first[v["log"]] = json.loads(open(v["log"], encoding="utf-8").readline())["episode_id"]
        cs = byep.get((first[v["log"]], int(v["upto"])))
        sibs[cs] += cs is not None
        if r.get("upto1") is None:
            continue
        if cs and v["kind"] == "chain" and not r.get("bar"):
            st[v["cell"]]["own paths under the stored return"] += 1
            continue
        if cs and v["kind"] != "chain":                                 # an ordinary start that is also a chain state: its stored return holds
            k = r["n"]
            b = [float(t["G"]) for t in pool[cs]["targets"] if int(t["k"]) >= k]
            if b and r["G"] is not None and r["G"] < max(b) - 1e-9:
                st[v["cell"]]["own paths under the stored return"] += 1
                continue
        own.append(dict(cell=v["cell"], state=cs or f"{first[v['log']]}@{v['upto']}", chain=bool(cs), log=r["log"], upto0=v["upto"], upto1=r["upto1"], G=r["G"], writer="9b", src="fresh",
                        ckpt=v["writer"]))
    with mp.Pool(int(os.environ.get("NW", "16"))) as mpool:
        W = mpool.map(walk, own, chunksize=8)
        good = collections.defaultdict(list)
        for w in W:
            st[w["cell"]]["own paths to hand-off"] += 1
            if w.get("fail"):
                st[w["cell"]]["own path fails: " + w["fail"].split(" ")[0]] += 1
            else:
                good[(w["cell"], w["state"])].append(w)
        # teacher: chain states with a group of own siblings and no own path at the stored return
        cand = []
        for en in ENUMS:
            for l in open(en + "/entries0.jsonl"):
                e = json.loads(l)
                s = e["state"]
                if s not in pool or sibs[s] < 8 or (e["cell"], s) in good or e["forced"]:
                    continue
                g = [t for t in pool[s]["targets"] if t["target"] == e["target"] and int(t["k"]) == e["k"]]
                if g:
                    cand.append(dict(cell=e["cell"], state=s, chain=True, log=e["log"], upto0=e["upto0"], upto1=e["upto1"], G=float(g[0]["G"]), writer=g[0]["writer"], src="teacher:" + e["src"], ckpt=""))
        best = collections.defaultdict(list)
        for w in mpool.map(walk, cand, chunksize=8):
            if w.get("fail"):
                st[w["cell"]]["teacher path fails: " + w["fail"].split(" ")[0]] += 1
            else:
                best[(w["cell"], w["state"])].append(w)
    rows = []
    for (c, s), L in sorted(good.items()):
        L.sort(key=lambda w: (0 if c.startswith("T2pub") or w["chain"] else -round(w["G"], 9), w["think"], w["log"]))
        rows += L[:MAXP]
        st[c]["states with an own path"] += 1
    for (c, s), L in sorted(best.items()):
        rows.append(min(L, key=lambda w: (-round(w["G"], 9), w["think"], w["log"])))
        st[c]["states with a teacher path"] += 1
    for w in rows:
        st[w["cell"]][f"paths {w['writer']} {w['src'].split(':')[0]}"] += 1
        st[w["cell"]][f"turns {w['writer']} {w['src'].split(':')[0]}"] += len(w["turns"])
    with open(out + "/paths.jsonl", "w") as f:
        for i, w in enumerate(rows):
            f.write(json.dumps(dict(w, path=i)) + "\n")
    json.dump({c: dict(sorted(v.items())) for c, v in sorted(st.items())}, open(out + "/select_report.json", "w"), indent=1)
    print(open(out + "/select_report.json").read())


if __name__ == "__main__":
    main()
