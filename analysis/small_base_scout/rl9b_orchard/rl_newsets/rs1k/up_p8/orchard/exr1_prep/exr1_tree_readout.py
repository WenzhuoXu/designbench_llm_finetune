"""Coordinator 12-19 11:45, part C1 / C2: exr1's own T3 / T2pub trees from stored files only (reads).
rollouts_gpg/stepNNNNN of exr1 (impl_exr1b's tree code, finish caches read only: T2pub exr1/t2cd_cache_b, T3
exr1/fin_cache_t3; a design no cache holds: leaf "not in cache"; a fin_t2cd run at the bound: leaf "not valued").
Step 2 keeps only episode files written after the exr1b resume (MIN_EPOCH); the stopped capped attempt is skipped.
tree root = the trunk file's branch.at_decision (Episode.from_log upto it); phase repair when the root holds no
raw-feasible design. Trunk: its file *t.jsonl; its own raw gain = its end incumbent strictly better raw than the root's.
usage: python3 exr1_tree_readout.py OUT.json MIN_EPOCH STEP...
"""
import glob
import json
import os
import statistics as st
import sys
from collections import Counter

R9 = "/project/community/wxu2/dopt_b1_9b"
RUN = R9 + "/exr1"


def main(out_path, tmin, steps):
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt_rl import t1tree, t2val, t3val
    from dopt_rl.pkval import feasible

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
    envs = {}
    out = {}
    for step in steps:
        res = {}
        for fam in ("T3", "T2pub"):
            imp, rep, trk = Counter(), Counter(), Counter()
            cross, fin = [], []
            files = sorted(glob.glob(RUN + "/rollouts_gpg/step%05d/*t.jsonl" % step))
            for tf in files:
                if os.path.getmtime(tf) < tmin:
                    continue
                hdr = json.loads(open(tf).readline())
                if hdr.get("family") != fam:
                    continue
                env = envs.get(fam) or envs.setdefault(fam, make_env(fam))
                k = int(hdr["branch"]["at_decision"])
                gps = []
                root = None
                for lf in (tf[:-len("t.jsonl")] + "l0.jsonl", tf[:-len("t.jsonl")] + "l1.jsonl"):
                    if not os.path.exists(lf) or os.path.getmtime(lf) < tmin:
                        continue
                    rs = [json.loads(l) for l in open(lf)]
                    try:
                        ep0, _ = Episode.from_log(rs, env, upto=k, resolve=False)
                        ep, _ = Episode.from_log(rs, env, resolve=False)
                    except Exception as e:                  # noqa: BLE001
                        if not imp["load_error"]:
                            print("load error", lf, repr(e)[-300:], flush=True)
                        imp["load_error"] += 1
                        continue
                    n0, c0 = len(ep0.nodes), int(ep0.calls)
                    inc = ep0.incumbent()
                    inc0 = None if inc is None or not feasible(inc) else int(inc.id)
                    root = (ep0, n0, c0, inc0)
                    C = imp if inc0 is not None else rep
                    C["leaves"] += 1
                    try:
                        tv = t1tree.leaf_return(ep, "improve" if inc0 is not None else "repair", n0, c0, inc0)
                    except KeyError:
                        C["not_in_cache"] += 1
                        gps.append(None)
                        continue
                    except RuntimeError:
                        C["not_valued_bound"] += 1
                        gps.append(None)
                        continue
                    if "error" in tv:
                        C["error"] += 1
                        gps.append(None)
                        continue
                    g = float(tv.get("Gp") or 0.0)
                    gps.append(g)
                    if inc0 is not None:
                        e = t1tree.incumbents(ep, n0, c0, int(ep.calls))[int(ep.calls)]
                        C["end_equals_start"] += int(e is None or e == inc0)
                        C["Gp_pos"] += int(g > 0.0)
                        C["D_neg"] += int(float(tv.get("D") or 0.0) < 0.0)
                    else:
                        C["feasible_end"] += int(bool(tv.get("feasible_end")))
                        if g > 0.0:
                            C["paid"] += 1
                            fp = (tv["wbar_feas"] * (tv["q_end"] - t1tree.Q_FEAS)) if tv.get("feasible_end") else 0.0
                            fin.append(fp)
                            cross.append(g - fp)
                if root is None or root[3] is None:
                    continue
                # trunk (improve trees): own raw gain vs best leaf paid
                ep0, n0, c0, inc0 = root
                rs = [json.loads(l) for l in open(tf)]
                try:
                    ept, _ = Episode.from_log(rs, env, resolve=False)
                except Exception:                           # noqa: BLE001
                    trk["load_error"] += 1
                    continue
                e = t1tree.incumbents(ept, n0, c0, int(ept.calls))[int(ept.calls)]
                mx = t1tree._maxdir(ept)
                gain = e is not None and e != inc0 and t1tree._better(float(ept.nodes[e].result.objective),
                                                                    float(ept.nodes[inc0].result.objective), mx)
                vals = [g for g in gps if g is not None]
                best_paid = bool(vals) and max(vals) > 0.0
                trk["trunks"] += 1
                trk["trunk_raw_gain"] += int(gain)
                trk["best_leaf_paid"] += int(best_paid)
                trk["best_leaf_paid_trunk_no_gain"] += int(best_paid and not gain)
            r = lambda C, k_, n="leaves": round(C[k_] / C[n], 3) if C[n] else None
            res[fam] = {"improve": dict(imp, end_equals_start_share=r(imp, "end_equals_start"),
                                        Gp_pos_share=r(imp, "Gp_pos"), D_neg_share=r(imp, "D_neg")),
                        "repair": dict(rep, feasible_end_share=r(rep, "feasible_end"),
                                       crossing_part_mean=round(st.mean(cross), 4) if cross else None,
                                       finished_part_mean=round(st.mean(fin), 4) if fin else None),
                        "trunks": dict(trk, share_paid_no_gain=r(trk, "best_leaf_paid_trunk_no_gain", "trunks"))}
        out[step] = res
        print(step, json.dumps(res), flush=True)
    json.dump(out, open(out_path, "w"), indent=1)
    print("written", out_path)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), [int(s) for s in sys.argv[3:]])
