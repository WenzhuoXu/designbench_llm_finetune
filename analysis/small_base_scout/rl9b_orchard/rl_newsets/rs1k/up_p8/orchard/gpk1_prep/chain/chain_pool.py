"""chain_pool.py TOKENIZER CHAINS_JSONL TURNS_JSONL GEN_DIR OLD_POOL_DIR OUT_POOL_DIR WORKERS (bundle python, CPU).

Picks the trajectories of the chain build, cuts the later starts, writes the new bridge pool (STAGE14_T4I_GEMINI.md 1.2 step 5
to 1.3 with the coordinator's gate, amendments 1 to 3 and 7).
  trajectory   of a start: the path whose window return G is highest with G > 0 and D = 0 (the shorter one at a tie); a second
               path when its final class differs and G > 0, neither path being the opening of the other
  entries      one per start with a trajectory (s_0, or the 27B's state s_k where s_0 gave nothing), and one per later state of
               each trajectory with >= 4 calls left whose remaining turns return G > 0 with D = 0 from that state (their own
               window value); two trajectories through one state share its entry
  turns        P (plain prompt ids), y (reply ids), log pi_ref(y | hinted prompt) without presence penalty
Pool: OLD_POOL_DIR/pool.jsonl without its T4|improve bridge states + the chain entries ("chain": [files of the trajectories]);
fixed_27b.jsonl unchanged; ref_lp.npy / index = the old ones with every chain turn's appended (key = the turn's gid);
states/ = the session logs the later starts open from; chains/<gid>.json = {gid, L, G, D, R, final_class, turns}.
Forecast sentences are masked by the trainer's own function on these ids (trainer_sgo._fc_mask), as for every guided row.
"""
import collections
import glob
import hashlib
import json
import os
import shutil
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_env as CE                                          # noqa: E402

C = lambda it: dict(sorted(collections.Counter(it).items(), key=lambda kv: str(kv[0])))    # noqa: E731


def pick(paths, T):
    ok = [p for p in paths if T[p[-1]]["env"]["G"] > 0 and abs(T[p[-1]]["env"]["D"]) <= 1e-12]
    ok.sort(key=lambda p: (-T[p[-1]]["env"]["G"], len(p)))
    if not ok:
        return []
    a = ok[0]
    for b in ok[1:]:
        n = min(len(a), len(b))
        if T[b[-1]]["env"]["class"] != T[a[-1]]["env"]["class"] and a[:n] != b[:n]:
            return [a, b]
    return [a]


def main():
    tok, chains_f, turns_f, gen, old, out, nw = sys.argv[1:8]
    CH = {c["prefix_id"]: c for c in map(json.loads, open(chains_f, encoding="utf-8"))}
    E = {e["prefix_id"]: e for e in map(json.loads, open(turns_f, encoding="utf-8")) if e["cell"] == "T4|improve"}
    T, runs, target, stat = {}, {}, {}, collections.defaultdict(collections.Counter)
    for f in sorted(glob.glob(f"{gen}/chain_[0-9]*.json")):
        s = json.load(open(f))
        T.update(s["turns"])
        runs.update(s["runs"])
        target.update(s["target"])
        for k, v in s["stat"].items():
            stat[k].update(v)
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(f"{tmp}/states")
    os.makedirs(f"{tmp}/chains")
    drop = ("a_star", "a_parent", "a_action", "verb", "verb_first", "n_params", "t_think_tokens", "t1_gate", "D_T", "t_value")
    ents, used, cuts = {}, set(), []

    def traj(tids, G, D, R):
        gid = "t4i:" + hashlib.md5("|".join(tids).encode()).hexdigest()[:16]
        fn = gid.replace(":", "_") + ".json"
        used.update(tids)
        json.dump({"gid": gid, "L": len(tids), "G": G, "D": D, "R": R, "final_class": T[tids[-1]]["env"]["class"],
                   "turns": [{"gid": "t4i:" + t, "P": T[t]["P"], "y": T[t]["y"], "think_tokens": T[t]["z_len"], "parent": T[t]["parent"],
                              "action": T[t]["env"]["action_text"], "answer_tokens": T[t]["y_len"] - T[t]["z_len"]} for t in tids]},
                  open(f"{tmp}/chains/{fn}", "w"))
        return {"gid": gid, "file": f"chains/{fn}", "L": len(tids), "G": G, "R": R, "tids": tids}

    def entry(pid, root, log, upto, calls, remaining, sv, R_T, offset, kind):
        e = {k: v for k, v in E[root].items() if k not in drop}
        e.update({"prefix_id": pid, "log": log, "upto": upto, "calls": calls, "remaining": remaining, "sv": sv, "R_T": R_T, "D_T": 0.0,
                  "source": "t4i_chain", "step_offset": offset, "root_prefix": root, "start_kind": kind, "chain": []})
        return e

    roots = []
    for rk, r in sorted(runs.items()):
        ps = pick(r["paths"], T)
        if not ps:
            continue
        c, s = CH[r["root"]], r["start"]
        roots.append((r["root"], r["k0"], ps))
        e = entry(f"c{r['k0']}:{r['root']}", r["root"], s["log"], s["upto"], s["calls"], s["remaining"], s["sv"],
                  c["R_T"] if r["k0"] == 0 else max(0.0, float(s["sv"]) - float(c["v_star"])), r["k0"],      # the 27B's own return from this start
                  "s0" if r["k0"] == 0 else "27B state")
        ents[e["prefix_id"]] = e
        for p in ps:
            v = T[p[-1]]["env"]
            e["chain"].append(traj(p, v["G"], v["D"], v["R"]))
            for k in range(1, len(p)):
                a = T[p[k - 1]]["env"]
                if a["remaining"] >= 4:
                    cuts.append((r["root"], r["k0"], p, k, {"log_start": a["log"], "upto_start": a["upto"], "log_end": v["log"], "upto_end": v["upto"]}))
    with Pool(int(nw), initializer=CE._init, initargs=(tok,)) as pool:
        vals = pool.map(CE._one, [("suffix", x[4]) for x in cuts], chunksize=2)
    n_cut = collections.Counter()
    for (root, k0, p, k, q), v in zip(cuts, vals):
        if "error" in v or v["werr"] or v["G"] is None:
            n_cut["error"] += 1
            continue
        if not (v["G"] > 0 and abs(v["D"]) <= 1e-12):
            n_cut["G <= 0" if v["G"] <= 0 else "D < 0"] += 1
            continue
        n_cut["admitted"] += 1
        pid = "s" + hashlib.md5("|".join(p[:k]).encode()).hexdigest()[:16]
        if pid not in ents:
            fn = f"states/{pid}.jsonl"
            shutil.copyfile(q["log_start"], f"{tmp}/{fn}")
            ents[pid] = entry(pid, root, fn, q["upto_start"], v["calls"], v["remaining"], v["sv"], v["R"], k0 + k, "9B state")
        ents[pid]["chain"].append(traj(p[k:], v["G"], v["D"], v["R"]))
    # pool files
    old_rows = [json.loads(l) for l in open(f"{old}/pool.jsonl", encoding="utf-8")]
    keep = [e for e in old_rows if e["cell"] != "T4|improve"]
    with open(f"{tmp}/pool.jsonl", "w", encoding="utf-8") as f:
        for e in keep + [ents[k] for k in sorted(ents)]:
            f.write(json.dumps(e) + "\n")
    shutil.copyfile(f"{old}/fixed_27b.jsonl", f"{tmp}/fixed_27b.jsonl")
    arr, idx = np.load(f"{old}/ref_lp.npy"), json.load(open(f"{old}/ref_lp_index.json"))
    add, off = [], int(arr.size)
    for t in sorted(used):
        if len(T[t]["ref_lp"]) != len(T[t]["y"]):
            raise RuntimeError(f"{t}: ref_lp {len(T[t]['ref_lp'])} != y {len(T[t]['y'])}")
        idx["t4i:" + t] = [off, len(T[t]["ref_lp"])]
        off += len(T[t]["ref_lp"])
        add.append(np.asarray(T[t]["ref_lp"], dtype=np.float32))
    np.save(f"{tmp}/ref_lp.npy", np.concatenate([arr.astype(np.float32)] + add))
    json.dump(idx, open(f"{tmp}/ref_lp_index.json", "w"))

    # report
    q_ = lambda a, b: round(a / b, 4) if b else None             # noqa: E731
    fin = lambda root, p: (T[p[-1]]["env"], target[root][-1])    # noqa: E731
    exact = near = same_sig = tot = 0
    for root, _k0, ps in roots:
        for p in ps:
            v, t = fin(root, p)
            tot += 1
            exact += v["class"] == t["class"]
            near += v["class"] == t["class"] or (v["sig"] == t["sig"] and v["places"] == t["places"])
            same_sig += v["sig"] == t["sig"]
    ch_ents = list(ents.values())
    first = [(root, k0, ps[0]) for root, k0, ps in roots]
    rep = {"chains_asked": len(CH), "roots_from_s0": sum(1 for _r, k, _p in roots if k == 0),
           "roots_from_27B_state_only": len({r for r, k, _p in roots if k} - {r for r, k, _p in roots if k == 0}),
           "starts_from_27B_states": sum(1 for _r, k, _p in roots if k), "roots_with_any": len({r for r, _k, _p in roots}),
           "root_coverage_by_27B_L": {str(L): [len({r for r, _k, _p in roots if CH[r]["L"] == L}), sum(c["L"] == L for c in CH.values())] for L in (1, 2, 3, 4)},
           "trajectories": tot, "second_trajectories": sum(len(ps) == 2 for _r, _k, ps in roots),
           "L_g_of_s0_roots_first": C(len(p) for _r, k, p in first if k == 0), "L_g_of_27B_state_starts_first": C(len(p) for _r, k, p in first if k),
           "suffix_cuts": dict(n_cut), "entries": len(ch_ents), "entries_by_kind": C(e["start_kind"] for e in ch_ents),
           "suffix_entries_by_L": C(e["chain"][0]["L"] for e in ch_ents if e["start_kind"] == "9B state"),
           "entries_by_L": C(e["chain"][0]["L"] for e in ch_ents), "boards": len({e["problem_id"] for e in ch_ents}),
           "final_class_exact": q_(exact, tot), "final_class_same_sheets_rotations_quarters": q_(near, tot), "final_same_sheets_rotations": q_(same_sig, tot),
           "G_over_27B": {"median_ratio_R": float(np.median([T[p[-1]]["env"]["R"] / CH[r]["R_T"] for r, k, p in first if k == 0])) if any(k == 0 for _r, k, _p in first) else None,
                          "R_g_at_least_R_T": sum(T[p[-1]]["env"]["R"] >= CH[r]["R_T"] for r, k, p in first if k == 0)},
           "turn_think_median": float(np.median([T[t]["z_len"] for t in used])) if used else None,
           "bridge_states_kept_from_the_old_pool": C(e["cell"] for e in keep), "old_T4|improve_states_out": len(old_rows) - len(keep),
           "filters": {k: dict(v) for k, v in stat.items()}, "ref_lp_tokens_added": int(sum(len(a) for a in add))}
    json.dump(rep, open(f"{tmp}/chain_report.json", "w"), indent=1)
    texts = []
    for root, k0, p in first:
        texts.append({"root": root, "problem_id": CH[root]["problem_id"], "k0": k0, "L_27B": CH[root]["L"], "R_T": CH[root]["R_T"],
                      "G": T[p[-1]]["env"]["G"], "R": T[p[-1]]["env"]["R"], "a27B": [s["action_text"] for s in CH[root]["steps"]],
                      "turns": [{"tid": t, "hint": T[t]["hint"], "z": T[t]["z"], "answer": T[t]["answer"], "tier": T[t]["tier"],
                                 "feasible": T[t]["env"]["feasible"], "G_so_far": T[t]["env"]["G"]} for t in p]})
    json.dump(texts, open(f"{gen}/chain_texts.json", "w"))
    os.system(f"cd {tmp} && sha1sum pool.jsonl fixed_27b.jsonl ref_lp.npy ref_lp_index.json > POOL_SHA1.txt && cat chains/*.json | sha1sum > CHAINS_SHA1.txt && cat states/*.jsonl | sha1sum >> CHAINS_SHA1.txt")
    os.rename(tmp, out)
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
