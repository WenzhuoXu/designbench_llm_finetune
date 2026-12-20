"""Coordinator 12-20 08:35: stage 8 (exr1) cause readout from stored files only (reads; finish caches read only).
train: exr1 rollouts_gpg steps, T3|improve and T2pub|improve trees (impl_exr1b tree code): per leaf raw gain, G+, D,
  the finish values F0 / F_end behind them, the leaf's own moves (verbs of its calls), and per tree whether the return
  part of the advantage has any contrast (G+ or D not equal over the valued leaves); rows / think tokens of those trees.
eval: held-out T3 episodes of two arms after the first raw-feasible design: move mix, calls that raise the incumbent,
  where the incumbent stops moving.
usage: python3 exr1_cause_readout.py train OUT.json MIN_EPOCH STEP...
       python3 exr1_cause_readout.py eval OUT.json PROBLEMS.jsonl NAME=GLOB_WITH_{k} ...   (seeds 0, 1, 2)
"""
import glob
import json
import os
import re
import statistics as st
import sys
from collections import Counter, defaultdict

R9 = "/project/community/wxu2/dopt_b1_9b"
RUN = R9 + "/exr1"
VERB = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\s*\(")


def verbs_of(n):
    t = getattr(n, "action_text", None)
    if not t:
        a = getattr(n, "action", None)
        t = json.dumps(a) if a is not None else ""
        return [v for v in re.findall(r'"([A-Z][A-Z0-9_]{2,})"', t) if v != "BUNDLE"]
    return [v for v in VERB.findall(t) if v != "BUNDLE"]


def kind_of(v):
    v = v.upper()
    if v.startswith(("ADD", "REMOVE", "DELETE", "SPLIT", "MERGE", "CONNECT", "DISCONNECT", "TOPO")):
        return "topology"
    if v.startswith(("MOVE", "SHIFT", "TRANSLATE", "SET_JOINT", "SET_NODE", "SET_POS", "SET_COORD")):
        return "geometry"
    if "MATERIAL" in v:
        return "material"
    return "sizing/param"


def call_class(vs):
    ks = {kind_of(v) for v in vs}
    if not ks:
        return "none"
    for k in ("topology", "geometry", "material"):
        if k in ks:
            return "has_" + k
    return "sizing_only"


def tok(rec):
    rp = rec.get("reply") or {}
    for k in ("think_tokens", "completion_tokens", "output_tokens", "n_tokens", "tokens"):
        v = rp.get(k) if isinstance(rp, dict) else None
        if isinstance(v, (int, float)):
            return float(v)
    u = rp.get("usage") if isinstance(rp, dict) else None
    if isinstance(u, dict):
        for k in ("completion_tokens", "output_tokens"):
            if isinstance(u.get(k), (int, float)):
                return float(u[k])
    return None


def setup_ro():
    from dopt_rl import t1tree, t2val, t3val

    def ro_t2(env, problem, design, start, design_key=None):
        key = design_key or env.key(design)
        p = t2val.cache_path(t2val._cache(), env, problem, key)
        if not os.path.exists(p):
            raise KeyError("not in cache")
        return json.load(open(p))

    def ro_t3(rec, node):
        o = t3val.cached(rec, node)
        if o is None:
            raise KeyError("not in cache")
        return o
    t2val.value = ro_t2
    t3val.finished = ro_t3
    return t1tree


def train(out_path, tmin, steps):
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt_rl.pkval import feasible
    t1tree = setup_ro()
    envs, out = {}, {}
    printed = False
    for step in steps:
        res = {}
        for fam in ("T3", "T2pub"):
            C = Counter()
            gp_all, gp_paid, d_all = [], [], []
            raw_rel, opg_rel, op_start = [], [], []      # raw-gain leaves: raw gain / s, (F0 - F_end) / s, F0 < r0
            verbs = {"paid": Counter(), "rawgain_unpaid": Counter(), "no_rawgain": Counter()}
            cls = {"paid": Counter(), "rawgain_unpaid": Counter(), "no_rawgain": Counter()}
            rows = Counter()
            trees = defaultdict(list)
            for tf in sorted(glob.glob(RUN + "/rollouts_gpg/step%05d/*t.jsonl" % step)):
                if os.path.getmtime(tf) < tmin:
                    continue
                hdr = json.loads(open(tf).readline())
                if hdr.get("family") != fam:
                    continue
                env = envs.get(fam) or envs.setdefault(fam, make_env(fam))
                k = int(hdr["branch"]["at_decision"])
                uid = os.path.basename(tf).split("__s")[0]
                trs = [json.loads(l) for l in open(tf)]
                tr_dec = [r for r in trs if r.get("type") == "decision" and k - 2 <= int(r.get("t", -1)) < k]
                lv = []
                for lf in (tf[:-len("t.jsonl")] + "l0.jsonl", tf[:-len("t.jsonl")] + "l1.jsonl"):
                    if not os.path.exists(lf) or os.path.getmtime(lf) < tmin:
                        continue
                    rs = [json.loads(l) for l in open(lf)]
                    if not printed:
                        d0 = next((r for r in rs if r.get("type") == "decision"), None)
                        if d0:
                            print("reply keys", sorted((d0.get("reply") or {}).keys()), flush=True)
                            printed = True
                    try:
                        ep0, _ = Episode.from_log(rs, env, upto=k, resolve=False)
                        ep, _ = Episode.from_log(rs, env, resolve=False)
                    except Exception as e:                  # noqa: BLE001
                        C["load_error"] += 1
                        continue
                    n0, c0 = len(ep0.nodes), int(ep0.calls)
                    inc = ep0.incumbent()
                    inc0 = None if inc is None or not feasible(inc) else int(inc.id)
                    if inc0 is None:
                        C["repair_leaves_skipped"] += 1
                        continue
                    C["leaves"] += 1
                    lf_dec = [r for r in rs if r.get("type") == "decision" and int(r.get("t", -1)) >= k]
                    own = [n for n in ep.nodes[n0:]]
                    vs = [v for n in own for v in verbs_of(n)]
                    ccl = [call_class(verbs_of(n)) for n in own]
                    mx = t1tree._maxdir(ep)
                    e = t1tree.incumbents(ep, n0, c0, int(ep.calls))[int(ep.calls)]
                    rawgain = e is not None and e != inc0 and t1tree._better(
                        float(ep.nodes[e].result.objective), float(ep.nodes[inc0].result.objective), mx)
                    C["raw_gain"] += int(rawgain)
                    try:
                        tv = t1tree.leaf_return(ep, "improve", n0, c0, inc0)
                    except KeyError:
                        C["not_in_cache"] += 1
                        tv = None
                    except RuntimeError:
                        C["not_valued_bound"] += 1
                        tv = None
                    if tv is not None and "error" in tv:
                        C["error"] += 1
                        tv = None
                    g = None if tv is None else float(tv.get("Gp") or 0.0)
                    dd = None if tv is None else float(tv.get("D") or 0.0)
                    grp = "paid" if (g or 0.0) > 0.0 else ("rawgain_unpaid" if rawgain else "no_rawgain")
                    verbs[grp].update(vs)
                    cls[grp].update(ccl)
                    C["calls_" + grp] += len(own)
                    C["leaves_" + grp] += 1
                    if tv is not None:
                        C["valued"] += 1
                        gp_all.append(g)
                        d_all.append(dd)
                        if g > 0.0:
                            gp_paid.append(g)
                        if rawgain and tv.get("F0") is not None:
                            s = float(tv["s"])
                            r0 = float(ep.nodes[inc0].result.objective)
                            re_ = float(ep.nodes[e].result.objective)
                            sg = 1.0 if mx else -1.0
                            raw_rel.append(sg * (re_ - r0) / s)
                            opg_rel.append(sg * (float(tv["F_end"]) - float(tv["F0"])) / s)
                            op_start.append(int(t1tree._better(float(tv["F0"]), r0, mx)))
                    lv.append((g, dd, sum(1 for _ in lf_dec), sum(tok(r) or 0.0 for r in lf_dec)))
                if lv:                                      # improve trees only (repair roots hold no leaf here)
                    trees[uid].append((lv, len(tr_dec), sum(tok(r) or 0.0 for r in tr_dec)))
            for uid, parts in trees.items():
                vals = [(g, d) for lv, _n, _t in parts for g, d, _r, _k in lv if g is not None]
                con = len(vals) >= 2 and (len({round(g, 12) for g, _ in vals}) > 1 or len({round(d, 12) for _, d in vals}) > 1)
                nr = sum(n + sum(r for _g, _d, r, _k in lv) for lv, n, _t in parts)
                nt = sum(t + sum(kk for _g, _d, _r, kk in lv) for lv, _n, t in parts)
                rows["trees"] += 1
                rows["trees_contrast"] += int(con)
                rows["rows"] += nr
                rows["rows_contrast"] += nr * int(con)
                rows["tok"] += nt
                rows["tok_contrast"] += nt * int(con)
            rd = lambda a, b: round(a / b, 3) if b else None
            n = C["leaves"]
            res[fam] = {
                "counts": dict(C),
                "raw_gain_share": rd(C["raw_gain"], n),
                "paid_share_of_valued": rd(len(gp_paid), C["valued"]),
                "Gp_mean_per_valued_leaf": round(st.mean(gp_all), 5) if gp_all else None,
                "Gp_mean_per_paid_leaf": round(st.mean(gp_paid), 5) if gp_paid else None,
                "D_mean_per_valued_leaf": round(st.mean(d_all), 5) if d_all else None,
                "rawgain_leaves_valued": len(raw_rel),
                "rawgain_paid_share": rd(sum(1 for x in opg_rel if x > 0), len(opg_rel)),
                "rawgain_op_improves_start_share": rd(sum(op_start), len(op_start)),
                "raw_gain_rel_median": round(st.median(raw_rel), 5) if raw_rel else None,
                "finish_gain_rel_median": round(st.median(opg_rel), 5) if opg_rel else None,
                "finish_gain_rel_list": [round(x, 5) for x in opg_rel],
                "raw_gain_rel_list": [round(x, 5) for x in raw_rel],
                "trees": dict(rows),
                "tree_contrast_share": rd(rows["trees_contrast"], rows["trees"]),
                "row_contrast_share": rd(rows["rows_contrast"], rows["rows"]),
                "tok_contrast_share": rd(rows["tok_contrast"], rows["tok"]),
                "verbs": {k_: dict(v.most_common(12)) for k_, v in verbs.items()},
                "call_class": {k_: dict(v) for k_, v in cls.items()},
            }
        out[step] = res
        print(step, json.dumps({f: {k_: v for k_, v in r.items() if not k_.endswith("_list") and k_ not in ("verbs", "call_class")}
                                for f, r in res.items()}), flush=True)
        json.dump(out, open(out_path, "w"), indent=1)
    print("written", out_path)


def evals(out_path, prob_file, arms):
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt_rl import t1tree
    from dopt_rl.pkval import feasible
    pids = [json.loads(l)["problem_id"] for l in open(prob_file) if l.strip()]
    st_tab = t1tree._stable()
    env = make_env("T3")
    out = {}
    for name, pat in arms:
        A = Counter()
        vb, cl_all, cl_raise = Counter(), Counter(), Counter()
        last_raise, after_last, n_post, gains, raises_per = [], [], [], [], []
        raise_rel = []
        per_ep = {}
        for seed in (0, 1, 2):
            for f in sorted(glob.glob(pat.replace("{k}", str(seed)))):
                rs = [json.loads(l) for l in open(f)]
                pid = rs[0].get("problem_id")
                if pid not in pids:
                    continue
                try:
                    ep, _ = Episode.from_log(rs, env, resolve=False)
                except Exception as e:                      # noqa: BLE001
                    A["load_error"] += 1
                    continue
                A["episodes"] += 1
                mx = t1tree._maxdir(ep)
                sg = 1.0 if mx else -1.0
                s = st_tab.get(pid) or abs(float(ep.nodes[0].result.objective))
                path = sorted((n for n in ep.nodes if n.result is not None and getattr(n, "call", None) is not None),
                              key=lambda n: (int(n.call), int(n.id)))
                best, c_first, first_obj = None, None, None
                raises = []
                post = 0
                for n in path:
                    fe = feasible(n)
                    if c_first is not None and int(n.call) > c_first:
                        post += 1
                        vs = verbs_of(n)
                        vb.update(vs)
                        cc = call_class(vs)
                        cl_all[cc] += 1
                        A["post_calls_feasible"] += int(fe)
                    if fe and (best is None or t1tree._better(float(n.result.objective), float(best.result.objective), mx)):
                        if best is not None and c_first is not None and int(n.call) > c_first:
                            raises.append(int(n.call))
                            cl_raise[call_class(verbs_of(n))] += 1
                            raise_rel.append(sg * (float(n.result.objective) - float(best.result.objective)) / s)
                        best = n
                        if c_first is None:
                            c_first, first_obj = int(n.call), float(n.result.objective)
                if c_first is None:
                    A["never_feasible"] += 1
                    continue
                A["feasible"] += 1
                c_end = int(ep.calls)
                n_post.append(post)
                raises_per.append(len(raises))
                last_raise.append(raises[-1] if raises else c_first)
                after_last.append(c_end - (raises[-1] if raises else c_first))
                gains.append(sg * (float(best.result.objective) - first_obj) / s)
                per_ep["%s__s%d" % (pid, seed)] = {"first_feasible_call": c_first, "raises": raises, "calls": c_end,
                                                    "gain_rel": round(gains[-1], 5)}
        m = lambda x: round(st.mean(x), 4) if x else None
        out[name] = {"counts": dict(A), "post_feasible_calls_mean": m(n_post),
                     "post_call_feasible_share": round(A["post_calls_feasible"] / max(1, sum(n_post)), 3),
                     "raises_per_episode_mean": m(raises_per),
                     "raise_share_of_post_calls": round(sum(raises_per) / max(1, sum(n_post)), 4),
                     "raise_step_rel_mean": m(raise_rel),
                     "last_raise_call_mean": m(last_raise), "calls_after_last_raise_mean": m(after_last),
                     "gain_rel_first_to_final_mean": m(gains),
                     "verbs_post": dict(vb.most_common(15)), "call_class_post": dict(cl_all),
                     "call_class_raise": dict(cl_raise),
                     "raise_rate_by_class": {k: round(cl_raise[k] / v, 4) for k, v in cl_all.items() if v},
                     "episodes": per_ep}
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "episodes"}), flush=True)
    json.dump(out, open(out_path, "w"), indent=1)
    print("written", out_path)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], float(sys.argv[3]), [int(s) for s in sys.argv[4:]])
    else:
        evals(sys.argv[2], sys.argv[3], [a.split("=", 1) for a in sys.argv[4:]])
