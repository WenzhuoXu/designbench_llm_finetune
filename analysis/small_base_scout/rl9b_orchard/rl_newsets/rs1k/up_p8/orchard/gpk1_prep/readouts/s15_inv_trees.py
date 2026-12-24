"""s15_inv_trees.py OUT.json KIT NAME=DIR[@CACHEROOT[+CACHEROOT..]] ... : stage 15 inventory, items 1-3, the stored base-27B trees.
Stored files only (stdlib; no solver, no finisher, no model). DIR/<root>/{DONE.json, stage_<r>.json, s<r>_b<k>.jsonl}
as beam_collect.py / s2_collect.py wrote them.
Per window (= stage) and branch with a stored gain (stage file "gains"):
  crossing window   d = the first raw-feasible design of the branch (oracle.feas_node)
  basin window T4   d = the first design of the branch's best class (oracle.best_class_first), made in the window
          T3        d = oracle.best_node, made in the window and in a class the window's start tree does not hold
          T1pub     d = oracle.d_end (raw incumbent of the window end, stored O above the start's)
  A basin gain whose best design is not a new one of that kind is counted as "old": it brings no chain.
Chain = PARENT pointers from d back to the first design that was in the start tree of the ROOT; every chain node is one
decision (one row). Rows of a root = union over its windows' winning branches (the winning trajectory); branches that gain
but do not win are written with win = 0.
clean (basin windows; sgo_value's D = 0): T4 the end incumbent's class value is not above the start incumbent's class value
(finish caches only; a missing cache entry -> null), T1pub by definition of the gain, T3 no stored rule (null).
"""
import collections
import glob
import hashlib
import importlib.util
import json
import os
import sys

OUT, KIT = sys.argv[1], sys.argv[2]
SETS = [a.split("=", 1) for a in sys.argv[3:]]
sp = importlib.util.spec_from_file_location("k", KIT + "/t4d1_score.py")
K = importlib.util.module_from_spec(sp)
sp.loader.exec_module(K)


def t3cls(d):
    inst = [int(v) for v in d.get("installed") or []]
    mats = [m if i else "-" for m, i in zip(d.get("mat") or [], inst)]
    return hashlib.sha1(json.dumps([inst, mats, d.get("offset")], sort_keys=True).encode()).hexdigest()[:16]


def cls(fam, d):
    if fam == "T4":
        return K.cls_of(K.disc(d))
    if fam == "T3":
        return t3cls(d)
    p = d.get("params") or {}
    return json.dumps({k: v for k, v in sorted(p.items()) if "_M_" in k})


feas = lambda n: bool(n["result"].get("feasible")) and n["result"].get("objective") is not None


def load(path):
    head, nodes, dec = None, {}, []
    used, last = 0, None
    for l in open(path, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if r["type"] == "header":
            head = r
        elif r["type"] == "supplied":
            n = r["node"]
            nodes[n["id"]] = {"n": n, "dec": None}
        elif r["type"] == "decision":
            o, rp = r["outcome"], r.get("reply") or {}
            nid = (r.get("node") or {}).get("id")
            x = {"t": r["t"], "k0": used, "designs": len(nodes), "kind": o["kind"], "call": o.get("call"),
                 "think": rp.get("think_tokens"), "budget": rp.get("think_end") == "budget" or bool(rp.get("forced_close")),
                 "imp": any(feas(v["n"]) for v in nodes.values()), "node": nid,
                 "ctx": [(r.get("context") or {}).get("k_used"), (r.get("context") or {}).get("prompt_len")]}
            x["prev"], x["npar"] = last, len(o["action"]["bundle"]) if isinstance(o.get("action"), dict) and "bundle" in o["action"] else 1
            if o["kind"] == "solve" and nid is not None:
                last = nid
            dec.append(x)
            used += int(o.get("charged") or 0)
            if nid is not None and nid not in nodes:
                nodes[nid] = {"n": r["node"], "dec": x}
    return head, nodes, dec


def fin(caches, pid, key):
    h = hashlib.sha1(str(key).encode()).hexdigest()[:24] + ".json"
    for c in caches:
        try:
            return json.load(open(f"{c}/fin_t4/{pid}/{h}"))
        except (OSError, ValueError):
            pass
    return None


def t4_clean(caches, pid, nodes, n0, inc0):
    """D = 0 of the window (sgo_value._t4_disp) from cached finishes; None when a finish is not cached."""
    f = [v["n"] for _, v in sorted(nodes.items()) if feas(v["n"])]
    if inc0 is None or not f:
        return None
    ie = min(f, key=lambda n: (n["result"]["objective"], n["id"]))
    k0, ke = cls("T4", nodes[inc0]["n"]["design"]), cls("T4", ie["design"])
    if k0 == ke:
        return 1

    def val(k, lim):
        m = [n for n in f if n["id"] < lim and cls("T4", n["design"]) == k]
        o = fin(caches, pid, m[0]["key"])
        if o is None:
            return None, None
        raw = min(n["result"]["objective"] for n in m)
        h = o.get("objective")
        return (raw if h is None else min(raw, float(h))), o.get("residual")
    a, _ = val(k0, n0)
    b, r = val(ke, 10 ** 9)
    if a is None or b is None:
        return None
    return int(not (b - a > (float(r) if r is not None else 0.0)))


O1 = {}


def o1(caches, pid, n):
    """T1pub finished value max(raw, op1p best) from the caches; None when not cached."""
    if not feas(n):
        return None
    if (tuple(caches), pid) not in O1:                       # the cache file name holds the problem version: index by content
        O1[(tuple(caches), pid)] = ix = {}
        for c in caches:
            for f in glob.glob(f"{c}/op1p/{pid}/*.json"):
                try:
                    j = json.load(open(f))
                    ix[str(j["design_key"])] = j.get("best_obj")
                except (OSError, ValueError, KeyError):
                    pass
    ix = O1[(tuple(caches), pid)]
    if str(n["key"]) not in ix:
        return None
    b = ix[str(n["key"])]
    return n["result"]["objective"] if b is None else max(n["result"]["objective"], float(b))


def label(fam, caches, pid, nodes, i, c, d):
    """Gate 3 label of chain node i on the chain c to d (rules of cbd1_prep/cbd_gates.py do_root)."""
    n, x = nodes[i]["n"], nodes[i]["dec"]
    p = nodes[n["parent"]]["n"] if n.get("parent") in nodes else None
    if not feas(n):
        return "post" if x["imp"] else "advance"
    if not x["imp"]:
        return "cross"
    if p is None or cls(fam, n["design"]) != cls(fam, p["design"]):
        return "class"
    if fam == "T1pub":
        if x["npar"] > 1:
            return "bundle"
        a, b = o1(caches, pid, n), o1(caches, pid, p)
        if feas(p) and (a is None or b is None):
            return "one_unknown"
        if feas(p) and a > b:
            return "lfull"
    k = cls(fam, nodes[d]["n"]["design"])
    arr = next((j for j in sorted(c) if feas(nodes[j]["n"]) and cls(fam, nodes[j]["n"]["design"]) == k), None)
    if x["prev"] is not None and n.get("parent") != x["prev"] and (arr is None or i < arr):
        return "backtrack"
    return "polish"


def chain(nodes, d, base):
    c = []
    while d is not None and d not in base:
        c.append(d)
        d = nodes[d]["n"].get("parent")
    return c[::-1]


def one(name, rd, caches):
    done = json.load(open(rd + "/DONE.json")) if os.path.exists(rd + "/DONE.json") else None
    if done and str(done.get("stop", "")).startswith("assigned"):
        return None
    root = (done or {}).get("root") or {}
    loc = lambda p: rd + "/" + os.path.basename(p)
    sts = sorted((json.load(open(f)) for f in glob.glob(rd + "/stage_*.json")), key=lambda s: s["stage"])
    rec = {"set": name, "root": os.path.basename(rd), "done": done is not None, "stop": (done or {}).get("stop"),
           "family": root.get("family"), "pid": root.get("problem_id"), "cell_stored": root.get("cell_kind") or root.get("phase"),
           "windows": [], "rows": []}
    base, seen = None, {}
    for s in sts:
        W = {"stage": s["stage"], "mode": s.get("mode"), "winner": s.get("winner"), "stop": s.get("stop"), "br": []}
        for b in s.get("branches") or []:
            if not b.get("ok") or b.get("oracle") is None or not os.path.exists(loc(b["log"])):
                W["br"].append({"b": b.get("branch"), "bad": 1})
                continue
            h, nodes, dec = load(loc(b["log"]))
            assert h["split"] == "train", rd
            fam, pid, n0, o = root.get("family") or h["problem"]["family"][:5], h["problem_id"], int(b["n0"]), b["oracle"]
            rec["family"], rec["pid"], fam = rec["family"] or fam, pid, rec["family"] or fam
            if base is None:
                base = set(range(n0))
                rec["start_call"], rec["start_designs"] = int(b["c0"]), n0
                rec["start_imp"] = b.get("inc0") is not None
                rec["t0"] = int((h.get("branch") or {}).get("at_decision") or 0)
                rec["H"] = s.get("H") or {"T1pub": 6}.get(fam, 4)
            win = [x for x in dec if x["k0"] >= int(b["c0"]) and (x["node"] is None or x["node"] >= n0)]
            g = bool((s.get("gains") or {}).get(str(b["branch"])))
            B = {"b": b["branch"], "gain": g, "bad_turns": sum(x["kind"] in ("refused", "malformed", "divergence") for x in win),
                 "budget_turns": sum(x["budget"] for x in win), "turns": len(win), "first": win[0]["kind"] if win else None}
            if g:
                if s["mode"] == "crossing":
                    d, new = o.get("feas_node"), True
                    B["clean"] = 1
                elif fam == "T4":
                    d = o.get("best_class_first")
                    new = d is not None and d >= n0
                    B["clean"] = t4_clean(caches, pid, nodes, n0, b.get("inc0"))
                elif fam == "T3":
                    d = o.get("best_node")
                    new = d is not None and d >= n0 and cls("T3", nodes[d]["n"]["design"]) not in {
                        cls("T3", v["n"]["design"]) for i, v in nodes.items() if i < n0}
                    B["clean"] = None
                else:
                    d = o.get("d_end")
                    new = d is not None and d >= n0
                    B["clean"] = 1
                    p, q = nodes[d]["n"]["design"]["params"], nodes[o["d_start"]]["n"]["design"]["params"]
                    ch = [k for k in q if p.get(k) != q[k]]
                    B["t1_gate"] = int(len(ch) >= 2 or any("_M_" in k for k in ch))
                B["d"], B["new"] = d, bool(new)
                if new:
                    c = chain(nodes, d, base)
                    B["chain"] = len(c)
                    for i in c:
                        x = nodes[i]["dec"]
                        lab = label(fam, caches, pid, nodes, i, c, d)
                        w = s["winner"] == b["branch"]
                        key = (i, x["t"], x["think"], x["k0"], nodes[i]["n"]["key"], nodes[i]["n"].get("parent"))
                        cc = 0 if s["mode"] == "crossing" else 1
                        if key in seen:
                            r = rec["rows"][seen[key]]
                            r["win"] = max(r["win"], int(w))
                            if w and (r["label"] == "polish" or not r.pop("lw", 1)):
                                r["label"] = lab
                            r["for"].append([s["stage"], b["branch"], cc])
                            continue
                        seen[key] = len(rec["rows"])
                        rec["rows"].append({"phase": "improve" if x["imp"] else "repair", "k0": x["k0"], "think": x["think"],
                                            "budget": x["budget"], "designs": x["designs"], "win": int(w), "call": x["call"],
                                            "label": lab, "node": i, "lw": int(w), "turn": x["t"] - rec["t0"] + 1, "ctx": x["ctx"],
                                            "for": [[s["stage"], b["branch"], cc]]})
            W["br"].append(B)
        rec["windows"].append(W)
    return rec


def main():
    res = []
    for name, spec in SETS:
        d, _, c = spec.partition("@")
        caches = [x for x in c.split("+") if x]
        for rd in sorted(glob.glob(d + "/*")):
            if not glob.glob(rd + "/stage_*.json"):
                res.append({"set": name, "root": os.path.basename(rd), "done": os.path.exists(rd + "/DONE.json"), "nostage": True,
                            "stop": json.load(open(rd + "/DONE.json")).get("stop") if os.path.exists(rd + "/DONE.json") else None})
                continue
            try:
                r = one(name, rd, caches)
            except Exception as e:                      # noqa: BLE001  reported, never dropped silently
                r = {"set": name, "root": os.path.basename(rd), "error": repr(e)}
            if r:
                res.append(r)
    json.dump(res, open(OUT, "w"))
    print(len(res), "records;", collections.Counter((r["set"], "error" if "error" in r else "nostage" if "nostage" in r else "ok") for r in res))
    print([r for r in res if "error" in r][:5])


if __name__ == "__main__":
    main()
