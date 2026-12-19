"""Coordinator 12-19 11:30: T1pub readout from stored files only (reads; writes one new JSON).
A. held-out T1pub episodes, txr1g19 vs pkb1g18 (episodes_T1pub/<method>/*.jsonl), per circuit and overall.
   phase "before" = decisions up to and including the one whose call gives the episode's first raw-feasible design
   (all decisions of an episode that never gets one); "after" = the decisions after it.
   per counted call (outcome kind solve): parameters changed = keys of design.params whose value differs from the
   parent node's; "M" = a changed key containing "_M_"; worst violation of a design = max(0, -min constraint margin),
   child vs parent node.
B. txr1 training rollouts (rollouts_gpg/stepNNNNN, T1pub leaves *l0 / *l1), root = the state before the first
   b1_learner decision of the tree, i.e. the trunk file's branch.at_decision (Episode.from_log upto it); phase repair when the root holds no raw-feasible design.
   leaf returns with impl_txr1e dopt_rl.t1tree (same operator version and cache op1p_cache for steps 1-19), the
   operator cache read only (a design the cache does not hold: leaf "not valued").
usage: python3 t1pub_readout.py OUT.json
"""
import glob
import json
import os
import statistics as st
import sys
from collections import Counter, defaultdict

R9 = "/project/community/wxu2/dopt_b1_9b"
ARMS = {"txr1g19": R9 + "/txr1_eval/meas/runs/sft/episodes_T1pub/txr1_qwen35_9b_g19",
        "pkb1g18": R9 + "/pkb1_eval/meas/runs/sft/episodes_T1pub/pkb1_qwen35_9b_g18"}
TXR1 = R9 + "/txr1"


def worst(res):
    cs = (res or {}).get("constraints") or []
    m = [c.get("margin") for c in cs if c.get("margin") is not None]
    return max(0.0, -min(m)) if m else None


def feas(res):
    return bool(res and res.get("feasible") and res.get("objective") is not None and not res.get("failure"))


def part_a():
    out = {}
    for arm, d in ARMS.items():
        per = defaultdict(lambda: {"before": Counter(), "after": Counter(), "nparams_before": [], "eps": 0,
                                   "never_feasible": 0})
        traces = {}
        for f in sorted(glob.glob(d + "/*.jsonl")):
            L = [json.loads(l) for l in open(f)]
            h = L[0]
            pid = h["problem_id"].replace("T1pub_", "")
            mx = str(((h.get("problem") or {}).get("objective") or {}).get("direction") or "max").lower().startswith("max")
            nodes = {}
            for r in L:
                if r["type"] == "supplied":
                    nodes[int(r["node"]["id"])] = r["node"]
            P = per[pid]
            P["eps"] += 1
            phase, best, calls, trace = "before", None, 0, []
            for n in nodes.values():
                if feas(n.get("result")):
                    phase = "after"
                    best = n["result"]["objective"] if best is None or (n["result"]["objective"] > best) == mx else best
            for r in L:
                if r["type"] != "decision":
                    continue
                oc = r.get("outcome") or {}
                kind = oc.get("kind")
                rep = r.get("reply") or {}
                C = P[phase]
                C["decisions"] += 1
                C["kind:" + str(kind)] += 1
                C["think_budget"] += int(rep.get("think_end") == "budget")
                if kind != "solve" or not r.get("node"):
                    continue
                n = r["node"]
                nodes[int(n["id"])] = n
                calls += 1
                par = nodes.get(int(oc["parent"])) if oc.get("parent") is not None else None
                p0 = ((par or {}).get("design") or {}).get("params") or {}
                p1 = (n.get("design") or {}).get("params") or {}
                ch = [k for k in p1 if p0.get(k) != p1.get(k)]
                C["calls"] += 1
                C["M_changed"] += int(any("_M_" in k for k in ch))
                C["cont_only"] += int(bool(ch) and not any("_M_" in k for k in ch))
                C["no_change"] += int(not ch)
                if phase == "before":
                    P["nparams_before"].append(len(ch))
                    w0, w1 = worst((par or {}).get("result")), worst(n.get("result"))
                    if w0 is not None and w1 is not None:
                        C["viol_falls" if w1 < w0 else ("viol_rises" if w1 > w0 else "viol_same")] += 1
                else:
                    C["leaves_feas"] += int(not feas(n.get("result")))
                    C["leaves_feas_from_feas_parent"] += int(feas((par or {}).get("result")) and not feas(n.get("result")))
                    C["from_feas_parent"] += int(feas((par or {}).get("result")))
                fe = feas(n.get("result"))
                if fe:
                    o = n["result"]["objective"]
                    if phase == "after" and best is not None and (o > best) == mx and o != best:
                        C["raise_inc"] += 1
                    if best is None or ((o > best) == mx and o != best):
                        best = o
                    if phase == "before":
                        phase = "after"
                trace.append(best)
            if phase == "before":
                P["never_feasible"] += 1
            if pid == "Peng_IAC":
                traces[f.rsplit("__", 1)[1][:-6]] = trace
        res = {}
        tot = {"before": Counter(), "after": Counter(), "nparams_before": [], "eps": 0, "never_feasible": 0}
        for pid, P in sorted(per.items()):
            res[pid] = summ(P)
            for k in ("before", "after"):
                tot[k].update(P[k])
            tot["nparams_before"] += P["nparams_before"]
            tot["eps"] += P["eps"]
            tot["never_feasible"] += P["never_feasible"]
        res["ALL"] = summ(tot)
        res["Peng_IAC_incumbent_by_call"] = traces
        out[arm] = res
    return out


def summ(P):
    b, a = P["before"], P["after"]
    s = lambda C, k, n: round(C[k] / C[n], 3) if C[n] else None
    nb = P["nparams_before"]
    return {"episodes": P["eps"], "never_feasible": P["never_feasible"],
            "before": {"calls": b["calls"], "decisions": b["decisions"], "M_share": s(b, "M_changed", "calls"),
                       "cont_only_share": s(b, "cont_only", "calls"), "no_change": b["no_change"],
                       "params_changed_median": st.median(nb) if nb else None,
                       "params_changed_mean": round(st.mean(nb), 2) if nb else None,
                       "nonsolve_kinds": {k[5:]: v for k, v in b.items() if k.startswith("kind:") and k != "kind:solve"},
                       "nonsolve_share": round(1 - b["kind:solve"] / b["decisions"], 3) if b["decisions"] else None,
                       "think_budget_share": s(b, "think_budget", "decisions"),
                       "viol": {"falls": b["viol_falls"], "rises": b["viol_rises"], "same": b["viol_same"]}},
            "after": {"calls": a["calls"], "decisions": a["decisions"], "leaves_feas_share": s(a, "leaves_feas", "calls"),
                      "leaves_feas_from_feas_parent": a["leaves_feas_from_feas_parent"],
                      "calls_from_feas_parent": a["from_feas_parent"],
                      "raise_inc_share": s(a, "raise_inc", "calls"), "M_share": s(a, "M_changed", "calls"),
                      "nonsolve_kinds": {k[5:]: v for k, v in a.items() if k.startswith("kind:") and k != "kind:solve"},
                      "think_budget_share": s(a, "think_budget", "decisions")}}


def part_b():
    os.environ.setdefault("DOPT_T1P_CACHE", TXR1 + "/op1p_cache")
    os.environ.setdefault("DOPT_T1P_QTABLE", R9 + "/impl_txr1e/configs/q_table_txr1.json")
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt_rl import t1tree
    from dopt_rl.pkval import feasible

    def ro_value(env, problem, design, start, design_key=None):     # the cache, read only
        key = design_key or env.key(design)
        p = t1tree.cache_path(t1tree._cache(), env, problem, key)
        if not os.path.exists(p):
            raise KeyError("not in the operator cache")
        return json.load(open(p))
    t1tree.value = ro_value
    env = make_env("T1pub")
    out = {}
    for step in range(3, 20):
        imp, rep = Counter(), Counter()
        cross, fin = [], []
        for f in sorted(glob.glob(TXR1 + "/rollouts_gpg/step%05d/*l[01].jsonl" % step)):
            rs = [json.loads(l) for l in open(f)]
            if rs[0].get("family") != "T1pub":
                continue
            tf = f[:-len("l0.jsonl")] + "t.jsonl"           # the tree root = the trunk's branch point
            try:
                k = int(json.loads(open(tf).readline())["branch"]["at_decision"])
            except Exception:                               # noqa: BLE001
                imp["no_trunk"] += 1
                continue
            try:
                ep0, _ = Episode.from_log(rs, env, upto=k, resolve=False)
                ep, _ = Episode.from_log(rs, env, resolve=False)
            except Exception as e:                          # noqa: BLE001
                if not imp["load_error"]:
                    print("load error", f, repr(e)[-300:], flush=True)
                imp["load_error"] += 1
                continue
            n0, c0 = len(ep0.nodes), int(ep0.calls)
            inc = ep0.incumbent()
            inc0 = None if inc is None or not feasible(inc) else int(inc.id)
            if inc0 is not None:
                C = imp
                C["leaves"] += 1
                try:
                    tv = t1tree.leaf_return(ep, "improve", n0, c0, inc0)
                except KeyError:
                    C["not_valued"] += 1
                    continue
                e = t1tree.incumbents(ep, n0, c0, int(ep.calls))[int(ep.calls)]
                C["end_equals_start"] += int(e is None or e == inc0)
                if tv.get("Gp", 0.0) > 0.0:
                    C["paid"] += 1
                    p0, p1 = ep.nodes[inc0].design.get("params", {}), ep.nodes[e].design.get("params", {})
                    ch = [kk for kk in p1 if p0.get(kk) != p1.get(kk)]
                    C["paid_M" if any("_M_" in kk for kk in ch) else "paid_cont_only"] += 1
            else:
                C = rep
                C["leaves"] += 1
                try:
                    tv = t1tree.leaf_return(ep, "repair", n0, c0, None)
                except KeyError:
                    C["not_valued"] += 1
                    continue
                C["feasible_end"] += int(bool(tv.get("feasible_end")))
                if tv.get("Gp", 0.0) > 0.0:
                    C["paid"] += 1
                    fpart = (tv["wbar_feas"] * (tv["q_end"] - t1tree.Q_FEAS)) if tv.get("feasible_end") else 0.0
                    fin.append(fpart)
                    cross.append(tv["Gp"] - fpart)
        r = lambda C, k: round(C[k] / C["leaves"], 3) if C["leaves"] else None
        out[step] = {"improve": dict(imp, paid_share=r(imp, "paid"), end_equals_start_share=r(imp, "end_equals_start")),
                     "repair": dict(rep, feasible_end_share=r(rep, "feasible_end"),
                                    crossing_part_mean=round(st.mean(cross), 4) if cross else None,
                                    finished_part_mean=round(st.mean(fin), 4) if fin else None)}
        print(step, json.dumps(out[step]), flush=True)
    return out


if __name__ == "__main__":
    A = part_a()
    print(json.dumps({k: v["ALL"] for k, v in A.items()}), flush=True)
    B = part_b()
    json.dump({"A": A, "B": B}, open(sys.argv[1], "w"), indent=1)
    print("written", sys.argv[1])
