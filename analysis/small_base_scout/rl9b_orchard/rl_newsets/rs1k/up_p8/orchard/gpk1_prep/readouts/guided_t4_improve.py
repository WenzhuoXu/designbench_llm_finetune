"""guided_t4_improve.py R9 RUN POOL S1 S2 OUT: T4|improve guided rows of updates S1..S2, from the stored session logs only.

1 unclean sessions: the turn (j = 0 stored guided reply, j > 0 current policy) and the kind
2 clean sessions with G <= 0: where the window's value comes from, lineage of the first move, class, undone elements
3 the 27B's stored R_T split at its first move (finish of that design read from the caches; nothing is run)
4 the same counts for the unguided sessions of the same visits

Value rule = beam_collect._t4_value / _gain: class value = min(finish of the class's first raw-feasible design, raw costs of
the class); R = sv - v when it exceeds the residual of the best class's finish, else 0. Recomputed window values are compared
with the trainer's sgo_val ("check"). A visit = (step, prefix_id, uid). Row = entry of the record's "guided" list; a visit
with one trace runs it in two sessions and is one row.
"""
import collections
import hashlib
import importlib.util
import json
import math
import os
import statistics as st
import sys

R9, RUN, POOL, S1, S2, OUT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
INVALID = {"refused", "malformed", "unfinished"}
CELL = "T4|improve"
CACHES = [RUN + "/fin_cache"] + [f"{R9}/{d}/fin_t4" for d in
                                 ("gpk1_build/x1/cache", "pool_sgo1/cache", "cbd1_s1/s1/cache", "cbd1_s2/s2/cache",
                                  "sgo1_coll/s13/cache")]
sys.path.insert(0, f"{R9}/t4d1_prep/kit")
_s = importlib.util.spec_from_file_location("t4d1_score_kit", f"{R9}/t4d1_prep/kit/t4d1_score.py")
SC = importlib.util.module_from_spec(_s)
_s.loader.exec_module(SC)


def cls(d):
    return SC.cls_of(SC.disc(d))


def fin(pid, key):
    """The stored finish or None; first cache that holds it."""
    h = hashlib.sha1(str(key).encode()).hexdigest()[:24] + ".json"
    for c in CACHES:
        try:
            with open(f"{c}/{pid}/{h}") as f:
                return json.load(f)
        except (OSError, ValueError):
            continue
    return None


def feas(n):
    return bool(n["result"].get("feasible")) and n["result"].get("objective") is not None


def load(path):
    """problem id, first window decision, nodes in id order (window flag), decision rows, incumbent before the window."""
    pid, at, nodes, decs, inc0 = None, 0, [], [], None
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        ty = r.get("type")
        if ty == "header":
            pid, at = r["problem_id"], int((r.get("branch") or {}).get("at_decision") or 0)
        elif ty == "decision":
            w = int(r["t"]) >= at
            if r.get("node"):
                nodes.append(dict(r["node"], win=w))
            if w:
                decs.append(r)
            else:
                inc0 = r.get("incumbent")
        elif r.get("node"):
            nodes.append(dict(r["node"], win=False))
    if inc0 is None:
        f = [n for n in nodes if not n["win"] and feas(n)]
        inc0 = min(f, key=lambda n: n["result"]["objective"])["id"] if f else None
    return pid, nodes, decs, inc0


def value(pid, nodes):
    """(value, best class, first node of it, residual, finishes not in the caches) over nodes."""
    val, first, res, miss = {}, {}, {}, 0
    for n in nodes:
        if not feas(n):
            continue
        k, raw = cls(n["design"]), float(n["result"]["objective"])
        if k in val:
            val[k] = min(val[k], raw)
            continue
        o = fin(pid, n["key"])
        miss += int(o is None)
        h = (o or {}).get("objective")
        val[k], first[k], res[k] = (raw if h is None else min(float(h), raw)), n["id"], (o or {}).get("residual")
    if not val:
        return None, None, None, None, miss
    b = min(val, key=lambda k: val[k])
    return val[b], b, first[b], res[b], miss


def flat(d, p=""):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flat(v, p + str(k) + "/"))
        else:
            out[p + str(k)] = json.dumps(v)
    return out


def ret(sv, v, r):
    g = float(sv) - float(v)
    return g if g > float(r or 0.0) else 0.0


def look(path, sv):
    """One window: first bad turn, all bad turns, first move, lineage, value source."""
    pid, nodes, decs, inc0 = load(path)
    o = {"pid": pid, "turns": len(decs), "bad": []}
    for j, d in enumerate(decs):
        k, te = str((d.get("outcome") or {}).get("kind")), str((d.get("reply") or {}).get("think_end"))
        if te == "budget" or k in INVALID:
            o["bad"].append({"j": j, "kind": k, "budget": te == "budget", "actor": (d.get("actor") or {}).get("checkpoint"),
                             "reason": str((d.get("outcome") or {}).get("reason"))[:400]})
    o["kind0"] = str((decs[0].get("outcome") or {}).get("kind")) if decs else None
    byid = {n["id"]: n for n in nodes}
    start = [n for n in nodes if not n["win"]]
    win = [n for n in nodes if n["win"]]
    root = decs[0].get("node") if decs else None
    o["root"] = root and root["id"]
    v, b, b1, r, miss = value(pid, nodes)
    o.update(v=v, best_first=b1, residual=r, fin_miss=miss, sv=sv, n_win=len(win))
    lin = set()
    for n in win:
        if root and (n["id"] == root["id"] or n.get("parent") in lin):
            lin.add(n["id"])
    if v is not None:
        startb = value(pid, start)
        o["best_in"] = ("start" if b in {cls(n["design"]) for n in start if feas(n)} else
                        "first_move" if root and b1 == root["id"] else "lineage" if b1 in lin else "outside")
        o["start_v"] = startb[0]
    if inc0 is not None and root:
        kinc, par = cls(byid[inc0]["design"]), byid.get(root.get("parent"))
        o["root_feas"] = feas(root)
        o["root_class_changed"] = cls(root["design"]) != kinc
        o["root_par_is_inc"] = root.get("parent") == inc0
        o["root_obj_minus_inc"] = (float(root["result"]["objective"]) - float(byid[inc0]["result"]["objective"])
                                   if feas(root) else None)
        o["root_viol"] = [c["name"] for c in (root["result"].get("constraints") or []) if (c.get("margin") or 0) < 0]
        later = [n for n in win if n["id"] != root["id"]]
        o["later"], o["later_out"] = len(later), sum(n["id"] not in lin for n in later)
        inc_end = decs[-1].get("incumbent")
        o["inc_end_in"] = "lineage" if inc_end in lin else "start" if not byid[inc_end]["win"] else "outside"
        o["class_end_changed"] = cls(byid[inc_end]["design"]) != kinc
        if par is not None:
            a, g = flat(par["design"]), flat(root["design"])
            ch = [k for k in set(a) | set(g) if a.get(k) != g.get(k)]
            back = 0.0
            for n in later:
                if n["id"] in lin and ch:
                    f = flat(n["design"])
                    back = max(back, sum(f.get(k) == a.get(k) for k in ch) / len(ch))
            o["undone_max"] = back
            o["class_back"] = any(n["id"] in lin and cls(n["design"]) == cls(par["design"]) for n in later) and \
                cls(root["design"]) != cls(par["design"])
        o.update(first(pid, start, root, sv))
    return o


def first(pid, start, root, sv):
    """Oracle value of start tree + the first move alone, from the caches."""
    if not feas(root):
        return {"first_case": "infeasible", "R1": 0.0, "v1": sv}
    k = cls(root["design"])
    same = [n for n in start if feas(n) and cls(n["design"]) == k]
    raw = float(root["result"]["objective"])
    if same:                                             # class already in the start tree: its finish is inside sv
        o = fin(pid, same[0]["key"])
        v1 = min(float(sv), raw)
        return {"first_case": "class of the start tree", "v1": v1, "R1": ret(sv, v1, (o or {}).get("residual"))}
    o = fin(pid, root["key"])
    if o is None:
        return {"first_case": "not in caches", "R1": None, "v1": None}
    h = o.get("objective")
    vc = raw if h is None else min(float(h), raw)
    v1 = min(float(sv), vc)
    return {"first_case": "new class", "v1": v1, "vc1": vc, "R1": ret(sv, v1, o.get("residual"))}


pool = {}
for l in open(POOL, encoding="utf-8"):
    e = json.loads(l)
    if e["cell"] == CELL:
        pool[e["prefix_id"]] = e

teach = {}


def teacher(pre):
    if pre in teach:
        return teach[pre]
    e = pool[pre]
    rd = f"{R9}/{e['tree_src']}/roots/{e['root_id']}"
    s = next(x for x in (json.load(open(f"{rd}/{f}")) for f in os.listdir(rd) if f.startswith("stage_") and f.endswith(".json"))
             if x.get("stage") == e["tree_stage"])
    b = next(x for x in s["branches"] if x["branch"] == e["t_branch"])
    t = look(f"{rd}/{os.path.basename(b['log'])}", float(e["sv"]))
    pid, nodes, decs, _ = load(f"{rd}/{os.path.basename(b['log'])}")
    t["root_key"] = (decs[0].get("node") or {}).get("key")
    t["root_cls"] = cls(decs[0]["node"]["design"]) if decs[0].get("node") else None
    t["R_T"], t["t_value"] = float(e["R_T"]), e.get("t_value")
    teach[pre] = t
    return t


rows, sess, chk = [], [], collections.Counter()
for l in open(RUN + "/gpk_records.jsonl"):
    rec = json.loads(l)
    s = int(rec["step"])
    if not S1 <= s <= S2:
        continue
    gr = [o for o in rec["guided"] if o["cell"] == CELL]
    pres = {o["prefix_id"] for o in gr}
    T = [t for t in rec["trajectories"] if t["cell"] == CELL and t.get("half") == "bridge" and t["prefix_id"] in pres]
    for t in T:
        p = f"{RUN}/rollouts_gpk/step{s:05d}/{t['uid']}__s{t['sess']}.jsonl"
        x = look(p, float(pool[t["prefix_id"]]["sv"]))
        x.update({k: t.get(k) for k in ("prefix_id", "uid", "sess", "guided", "gid", "G", "D", "mfail", "budget_any", "fail_any",
                                       "clean0")}, step=s)
        x["clean"] = bool(t["clean0"]) and not t["mfail"]
        sv = t.get("sgo_val") or {}
        x["u_scale"], x["R"] = sv.get("u_scale"), sv.get("R")
        if sv.get("value") is not None and x["v"] is not None:
            chk["value_same" if abs(float(sv["value"]) - x["v"]) < 1e-9 else "value_differs"] += 1
            chk["R_same" if abs(float(sv["R"]) - ret(x["sv"], x["v"], x["residual"])) < 1e-9 else "R_differs"] += 1
        else:
            chk["no_stored_value"] += 1
        chk["bad_flag_same" if bool(x["bad"]) == bool(t["mfail"]) else "bad_flag_differs"] += 1
        if t.get("guided") is not None:
            q = teacher(t["prefix_id"])
            root = load(p)[2][0].get("node")
            x["same_design_as_27b"] = bool(root) and root["key"] == q["root_key"]
            x["same_class_as_27b"] = bool(root) and cls(root["design"]) == q["root_cls"]
        sess.append(x)
    for o in gr:
        v = [x for x in sess if x["step"] == s and x["prefix_id"] == o["prefix_id"] and x["gid"] == o["gid"]]
        rows.append(dict({k: o.get(k) for k in ("cell", "prefix_id", "gid", "G_g", "max_on", "admit", "why", "n_sess")}, step=s,
                         ix=[sess.index(x) for x in v]))

json.dump({"rows": rows, "sess": sess, "teacher": teach}, open(OUT, "w"))
C = lambda it: dict(collections.Counter(it).most_common())
print("rows", len(rows), "why", C(r["why"] if not r["admit"] else "admit" for r in rows), "sessions per row", C(len(r["ix"]) for r in rows))
print("check", dict(chk))


def badkind(b):
    return ("budget+" if b["budget"] else "") + b["kind"]


def unclean(X, name):
    U = [x for x in X if not x["clean"]]
    print(f"\n[{name}] sessions {len(X)} unclean {len(U)} ({len(U) / max(1, len(X)):.3f})")
    print("  first bad turn j", C(x["bad"][0]["j"] if x["bad"] else "none" for x in U))
    print("  any bad at j=0", sum(any(b["j"] == 0 for b in x["bad"]) for x in U))
    print("  kind of first bad turn", C(badkind(x["bad"][0]) if x["bad"] else f"kind0={x['kind0']}" for x in U))
    print("  sessions with budget / invalid / both", sum(x["budget_any"] and not x["fail_any"] for x in U),
          sum(x["fail_any"] and not x["budget_any"] for x in U), sum(x["fail_any"] and x["budget_any"] for x in U))
    print("  turns bad / all turns after j=0", sum(b["j"] > 0 for x in X for b in x["bad"]), sum(max(0, x["turns"] - 1) for x in X),
          "at j=0", sum(b["j"] == 0 for x in X for b in x["bad"]), len(X))
    print("  R recomputed > 0 on unclean", sum(x["v"] is not None and ret(x["sv"], x["v"], x["residual"]) > 0 for x in U))
    ex = [b["reason"] for x in U for b in x["bad"] if b["kind"] in ("refused", "malformed")]
    print("  refusal texts", len(ex))
    for e in ex[:12]:
        print("     ", e[-260:].replace("\n", " "))


def zero(X, name):
    K = [x for x in X if x["clean"]]
    Z = [x for x in K if not float(x["G"] or 0) > 0]
    print(f"\n[{name}] clean {len(K)} G<=0 {len(Z)} ({len(Z) / max(1, len(K)):.3f})")
    for f in ("best_in", "first_case", "root_feas", "root_class_changed", "class_end_changed", "class_back", "inc_end_in",
              "root_par_is_inc", "same_design_as_27b", "same_class_as_27b"):
        print(f"  {f}: G<=0 {C(x.get(f) for x in Z)} | G>0 {C(x.get(f) for x in K if x not in Z)}")
    print("  later nodes", sum(x.get("later", 0) for x in Z), "outside lineage", sum(x.get("later_out", 0) for x in Z),
          "sessions with any outside", sum(x.get("later_out", 0) > 0 for x in Z), "all later outside",
          sum(x.get("later", 0) > 0 and x["later_out"] == x["later"] for x in Z))
    print("  undone_max: 0", sum(x.get("undone_max") == 0 for x in Z), "part", sum(0 < (x.get("undone_max") or 0) < 1 for x in Z), "all",
          sum(x.get("undone_max") == 1 for x in Z))
    print("  first move new class: finish - sv", sorted(round(x["vc1"] - x["sv"], 4) for x in Z if x.get("vc1") is not None))
    print("  violated by first move", C(tuple(sorted({c.split('_')[0] for c in x.get("root_viol") or []})) for x in Z if x.get("root_feas") is False))


G = [x for x in sess if x["guided"] is not None]
Ung = [x for x in sess if x["guided"] is None]
for nm, X in (("guided", G), ("unguided", Ung)):
    unclean(X, nm)
    zero(X, nm)

print("\nrow level")
UR = [r for r in rows if r["why"] == "unclean"]
print("  unclean rows", len(UR), "first bad j", C(min(b["j"] for i in r["ix"] for b in sess[i]["bad"]) if any(sess[i]["bad"] for i in r["ix"]) else "none" for r in UR))
ZR = [r for r in rows if r["why"] == "G<=0"]
for f in ("best_in", "first_case", "root_class_changed", "class_end_changed", "same_design_as_27b", "same_class_as_27b"):
    print("  G<=0 rows", len(ZR), f, C(tuple(sess[i].get(f) for i in r["ix"]) for r in ZR))


def split(L, name):
    """L: (R1, R, sv, v1, v, scale)"""
    P = [x for x in L if x[0] is not None]
    pos = [x for x in P if x[1] > 0]
    print(f"\n[{name}] n {len(L)} first-move value known {len(P)} with R > 0 {len(pos)}")
    if not pos:
        return
    sh = [min(1.0, x[0] / x[1]) for x in pos]
    print("  R1 = 0:", sum(x[0] == 0 for x in pos), " 0 < R1 < R:", sum(0 < x[0] < x[1] - 1e-9 for x in pos), " R1 = R:",
          sum(x[0] >= x[1] - 1e-9 for x in pos))
    print("  USD mean R %.3f first %.3f later %.3f | medians %.3f %.3f %.3f" % (
        st.mean(x[1] for x in pos), st.mean(x[0] for x in pos), st.mean(x[1] - x[0] for x in pos), st.median(x[1] for x in pos),
        st.median(x[0] for x in pos), st.median(x[1] - x[0] for x in pos)))
    print("  first share: mean %.3f median %.3f, of sums %.3f" % (st.mean(sh), st.median(sh), sum(x[0] for x in pos) / sum(x[1] for x in pos)))
    u = [(lambda U: ((U(x[3]) - U(x[2])) if x[0] > 0 else 0.0, U(x[4]) - U(x[2])))(lambda f, o=x[5]: -math.log(max(0.0, f) + o)) for x in pos if x[5]]
    if u:
        print("  utility (n %d) mean G %.3f first %.3f later %.3f, first share of sums %.3f" % (
            len(u), st.mean(b for a, b in u), st.mean(a for a, b in u), st.mean(b - a for a, b in u), sum(a for a, b in u) / sum(b for a, b in u)))


sc = {x["prefix_id"]: x["u_scale"] for x in sess if x["u_scale"]}
tl = [(teach[r["prefix_id"]], r) for r in rows]
split([(t["R1"], t["R_T"], t["sv"], t["v1"], t["v"], sc.get(r["prefix_id"])) for t, r in tl], "27B, 127 rows")
print("  27B first_case", C(t["first_case"] for t, r in tl), "class changed", C(t["root_class_changed"] for t, r in tl))
print("  27B stored R_T vs recomputed", C(abs(t["R_T"] - ret(t["sv"], t["v"], t["residual"])) < 1e-6 for t, r in tl), "states", len(teach),
      "27B windows with a bad turn", sum(bool(t["bad"]) for t, r in tl))
for w in ("unclean", "G<=0", "G<=max_on", None):
    split([(t["R1"], t["R_T"], t["sv"], t["v1"], t["v"], sc.get(r["prefix_id"])) for t, r in tl if (r["why"] == w if w else r["admit"])],
          f"27B, rows {w or 'admitted'}")
K = [x for x in G if x["clean"]]
split([(x.get("R1"), ret(x["sv"], x["v"], x["residual"]), x["sv"], x.get("v1"), x["v"], x["u_scale"]) for x in K if x["v"] is not None], "guided clean sessions")
K = [x for x in Ung if x["clean"]]
split([(x.get("R1"), ret(x["sv"], x["v"], x["residual"]), x["sv"], x.get("v1"), x["v"], x["u_scale"]) for x in K if x["v"] is not None], "unguided clean sessions")
pr = [(x.get("R1"), teach[x["prefix_id"]]["R1"], x["same_design_as_27b"], x["same_class_as_27b"], x.get("first_case")) for x in G]
print("\nguided first move vs the 27B's, all guided sessions", len(pr), "same design", sum(p[2] for p in pr), "same class", sum(p[3] for p in pr),
      "first_case", C(p[4] for p in pr))
b = [p for p in pr if p[0] is not None and p[1] is not None]
print("  both known", len(b), "guided R1 > 0", sum(p[0] > 0 for p in b), "27B R1 > 0", sum(p[1] > 0 for p in b), "both", sum(p[0] > 0 and p[1] > 0 for p in b),
      "guided above / equal / below", sum(p[0] > p[1] + 1e-9 for p in b), sum(abs(p[0] - p[1]) <= 1e-9 for p in b), sum(p[0] < p[1] - 1e-9 for p in b))
