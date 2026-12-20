"""Coordinator 12-20 08:55: stage 7 (txr1) T1pub|repair cause readout from stored files only (reads; op1p_cache read only).
train: txr1 rollouts_gpg steps, T1pub leaves whose tree root (trunk's branch.at_decision) holds no raw-feasible design.
  per leaf: feasible end, violation reduction V[c0] - V[c_end] (t1tree.violations, least violation held), G+ (impl_txr1e
  t1tree.leaf_return 'repair'; a feasible end whose finish value the cache lacks: G+ "not valued"), own calls' verbs and
  changed parameters (M = a key containing "_M_"), spec lines violated at the root's least-violation design and at the
  leaf's least-violation design.
eval: held-out T1pub episodes per arm: first raw-feasible call per circuit and seed; per spec line, calls before first
  feasibility at which the least-violation design held so far violates it, and the last such call.
usage: python3 t1pub_repair_cause.py train OUT.json STEP...
       python3 t1pub_repair_cause.py eval OUT.json PROBLEMS.jsonl NAME=GLOB_WITH_{k} ...
"""
import glob
import json
import math
import re
import statistics as st
import sys
from collections import Counter, defaultdict

R9 = "/project/community/wxu2/dopt_b1_9b"
TXR1 = R9 + "/txr1"
VERB = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\s*\(")


def rank(x):
    o = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return round(num / den, 3) if den else None


def lines_violated(cons):
    out = []
    for c in cons or []:
        m = c.get("margin") if isinstance(c, dict) else getattr(c, "margin", None)
        nm = c.get("name") if isinstance(c, dict) else getattr(c, "name", None)
        if m is None or not math.isfinite(float(m)) or float(m) < 0.0:
            out.append(str(nm))
    return out


def train(out_path, steps):
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt_rl import t1tree
    from dopt_rl.pkval import feasible
    from dopt_rl.reward import design_violation

    def ro_value(env, problem, design, start, design_key=None):
        key = design_key or env.key(design)
        p = t1tree.cache_path(t1tree._cache(), env, problem, key)
        try:
            return json.load(open(p))
        except FileNotFoundError:
            raise KeyError("not in the operator cache")
    t1tree.value = ro_value
    env = make_env("T1pub")
    out = {}
    POOL = {g: {"verbs": Counter(), "calls": Counter(), "fixed": Counter(), "still": Counter(), "root_viol": Counter(),
                "leaves": 0} for g in ("feasible_end", "reduced_not_feasible", "no_reduction")}
    for step in steps:
        C = Counter()
        G, DV, FE = [], [], []
        g_feas, g_part = [], []
        for f in sorted(glob.glob(TXR1 + "/rollouts_gpg/step%05d/*l[01].jsonl" % step)):
            rs = [json.loads(l) for l in open(f)]
            if rs[0].get("family") != "T1pub":
                continue
            tf = f[:-len("l0.jsonl")] + "t.jsonl"
            try:
                k = int(json.loads(open(tf).readline())["branch"]["at_decision"])
                ep0, _ = Episode.from_log(rs, env, upto=k, resolve=False)
                ep, _ = Episode.from_log(rs, env, resolve=False)
            except Exception as e:                          # noqa: BLE001
                if not C["load_error"]:
                    print("load error", f, repr(e)[-300:], flush=True)
                C["load_error"] += 1
                continue
            n0, c0 = len(ep0.nodes), int(ep0.calls)
            inc = ep0.incumbent()
            if inc is not None and feasible(inc):
                continue
            C["leaves"] += 1
            c_end = int(ep.calls)
            n_c = len(ep.problem.get("constraints") or [])
            V = t1tree.violations(ep, n0, c0, c_end)
            incs = t1tree.incumbents(ep, n0, c0, c_end)
            fe = incs[c_end] is not None
            red = fe or float(V[c_end]) < float(V[c0])
            C["feasible_end"] += int(fe)
            C["reduced"] += int(red)
            grp = "feasible_end" if fe else ("reduced_not_feasible" if red else "no_reduction")
            P = POOL[grp]
            P["leaves"] += 1
            byid = {int(n.id): n for n in ep.nodes}
            for n in ep.nodes[n0:]:
                t = getattr(n, "action_text", None) or ""
                P["verbs"].update(v for v in VERB.findall(t) if v != "BUNDLE")
                par = byid.get(int(n.parent)) if n.parent is not None else None
                p0 = ((par.design if par is not None else {}) or {}).get("params") or {}
                p1 = (n.design or {}).get("params") or {}
                ch = [kk for kk in p1 if p0.get(kk) != p1.get(kk)]
                P["calls"]["M" if any("_M_" in kk for kk in ch) else ("cont_only" if ch else "no_change")] += 1
            r_best = min(ep.nodes[:n0], key=lambda n: design_violation(n.result, n_c))
            e_best = min(ep.nodes, key=lambda n: design_violation(n.result, n_c))
            l0 = set(lines_violated(getattr(r_best.result, "constraints", None)))
            l1 = set(lines_violated(getattr(e_best.result, "constraints", None))) if not fe else set()
            P["root_viol"].update(l0)
            P["fixed"].update(l0 - l1)
            P["still"].update(l1)
            try:
                tv = t1tree.leaf_return(ep, "repair", n0, c0, None)
            except KeyError:
                C["not_valued"] += 1
                continue
            g = float(tv.get("Gp") or 0.0)
            C["valued"] += 1
            C["paid"] += int(g > 0.0)
            C["paid_feasible"] += int(g > 0.0 and fe)
            G.append(g)
            DV.append(float(V[c0]) - float(V[c_end]))
            FE.append(int(fe))
            if fe:
                g_feas.append(g)
            elif g > 0.0:
                g_part.append(g)
        rd = lambda a, b: round(a / b, 3) if b else None
        out[step] = {"counts": dict(C), "feasible_end_share": rd(C["feasible_end"], C["leaves"]),
                     "reduced_share": rd(C["reduced"], C["leaves"]), "paid_share": rd(C["paid"], C["valued"]),
                     "paid_feasible_share": rd(C["paid_feasible"], C["paid"]),
                     "rho_G_dV": spearman(G, DV), "rho_G_feasible": spearman(G, FE),
                     "G_mean_feasible_end": round(st.mean(g_feas), 4) if g_feas else None,
                     "G_mean_paid_not_feasible": round(st.mean(g_part), 4) if g_part else None,
                     "G_sum_share_from_feasible_end": rd(sum(g_feas), sum(g_feas) + sum(g_part))}
        print(step, json.dumps(out[step]), flush=True)
        json.dump({"steps": out, "pool": POOL}, open(out_path, "w"), indent=1)
    for g, P in POOL.items():
        print(g, P["leaves"], "calls", dict(P["calls"]), "verbs", dict(P["verbs"].most_common(8)),
              "root_viol", dict(P["root_viol"]), "fixed", dict(P["fixed"]), "still", dict(P["still"]), flush=True)
    json.dump({"steps": out, "pool": POOL}, open(out_path, "w"), indent=1)
    print("written", out_path)


def evals(out_path, prob_file, arms):
    pids = [json.loads(l)["problem_id"] for l in open(prob_file) if l.strip()]
    out = {}
    for name, pat in arms:
        per = {}
        line_calls, line_last, line_eps = Counter(), defaultdict(list), Counter()
        for seed in (0, 1, 2):
            for f in sorted(glob.glob(pat.replace("{k}", str(seed)))):
                L = [json.loads(l) for l in open(f)]
                pid = L[0].get("problem_id")
                if pid not in pids:
                    continue
                nodes = []
                for r in L:
                    n = r.get("node")
                    if isinstance(n, dict) and n.get("result") is not None:
                        nodes.append(n)
                seen, ordered = set(), []
                for n in nodes:
                    if int(n["id"]) not in seen:
                        seen.add(int(n["id"]))
                        ordered.append(n)
                ordered.sort(key=lambda n: (int(n.get("call") or 0), int(n["id"])))
                best_v, best_lines, c_first = None, None, None
                last_call = 0
                lines_seen = Counter()
                ep_last = {}
                for n in ordered:
                    res = n["result"]
                    c = int(n.get("call") or 0)
                    last_call = max(last_call, c)
                    fe = bool(res.get("feasible") and res.get("objective") is not None and not res.get("failure"))
                    if fe:
                        c_first = c
                        break
                    lv = lines_violated(res.get("constraints"))
                    v = sum(math.log1p(min(1e6, max(0.0, -float(cc["margin"])))) if cc.get("margin") is not None
                            and math.isfinite(float(cc["margin"])) else math.log1p(1e6)
                            for cc in (res.get("constraints") or []))
                    if best_v is None or v < best_v:
                        best_v, best_lines = v, lv
                    for ln in best_lines or []:
                        lines_seen[ln] += 1
                        ep_last[ln] = c
                for ln, c_ in ep_last.items():
                    line_last[ln].append(c_)
                for ln, cnt in lines_seen.items():
                    line_calls[ln] += cnt
                    line_eps[ln] += 1
                per["%s__s%d" % (pid.replace("T1pub_", ""), seed)] = {
                    "first_feasible_call": c_first, "last_call": last_call,
                    "still_violated_at_end_or_last_before_feasible": best_lines}
        lasts = {ln: round(st.mean(v), 2) for ln, v in line_last.items()}
        ff = [v["first_feasible_call"] for v in per.values() if v["first_feasible_call"] is not None]
        out[name] = {"episodes": per, "never_feasible": sum(1 for v in per.values() if v["first_feasible_call"] is None),
                     "first_feasible_mean": round(st.mean(ff), 2) if ff else None,
                     "line_calls_violated_in_best": dict(line_calls), "line_episodes_violated": dict(line_eps),
                     "line_last_violated_call_mean": lasts}
        print(name, json.dumps({k: v for k, v in out[name].items()}), flush=True)
    json.dump(out, open(out_path, "w"), indent=1)
    print("written", out_path)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], [int(s) for s in sys.argv[3:]])
    else:
        evals(sys.argv[2], sys.argv[3], [a.split("=", 1) for a in sys.argv[4:]])
