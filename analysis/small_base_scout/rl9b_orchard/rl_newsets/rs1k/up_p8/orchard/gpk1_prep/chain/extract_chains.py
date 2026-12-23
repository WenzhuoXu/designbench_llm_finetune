"""extract_chains.py R9 TURNS_JSONL OUT_DIR (STAGE14_T4I_GEMINI.md 1.1 with the coordinator's gate, 12-23; CPU, stored files only).

Per admitted T4|improve state of the 27B trees (turns.jsonl of gpk1_build/x1; R_T > 0 on its best branch with D = 0):
  d*      the 27B's best new-class design of the window: among the raw-feasible window designs whose class (t4val.class_key:
          sheet materials, rotations, part and pad positions) is not in the start tree, the class with the lowest value (class
          value = min of the finish of its first raw-feasible design and the raw costs of its designs, beam_collect._t4_value);
          d* is the design that attains it (the finished one first). A chain needs start value - value(d*) > residual.
  chain   the PARENT pointers from d* back to the first design of the start tree: dead ends, revisits, refusals and the 27B's
          other calls drop out; the 27B's texts are never read. L = number of edits, 1 to 4.
Held aside (md5 of prefix_id, residue 0 of 5, render_gpk1f.held_aside) and every state on a held-aside state's branches: a window
whose start log is a branch log of a held-aside state, or whose start tree is a held-aside state's start tree, is left out.
Outputs: chains.jsonl (one row per window with a chain), report.json.
"""
import collections
import hashlib
import json
import math
import os
import sys

R9, TURNS, OUT = sys.argv[1:4]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from t4look import cls, feas, fin, load, sig                      # noqa: E402

held = lambda p: int(hashlib.md5(p.encode()).hexdigest(), 16) % 5 == 0
C = lambda it: dict(sorted(collections.Counter(it).items(), key=lambda kv: str(kv[0])))


def norm(p):
    """roots/<root>/<file> of a tree log (trees collected on drc carry other prefixes)."""
    p = str(p).split("/roots/")
    return p[1] if len(p) == 2 else p[0]


def branch(e):
    rd = f"{R9}/{e['tree_src']}/roots/{e['root_id']}"
    for f in sorted(os.listdir(rd)):
        if f.startswith("stage_") and f.endswith(".json"):
            s = json.load(open(f"{rd}/{f}"))
            if s.get("stage") == e["tree_stage"]:
                b = next(x for x in s["branches"] if x["branch"] == e["t_branch"])
                return s, f"{rd}/{os.path.basename(b['log'])}"
    raise RuntimeError(f"no stage file for {e['prefix_id']}")


def main():
    os.makedirs(OUT, exist_ok=True)
    E = [json.loads(l) for l in open(TURNS, encoding="utf-8")]
    E = [e for e in E if e["cell"] == "T4|improve"]
    H = [e for e in E if held(e["prefix_id"])]
    N = [e for e in E if not held(e["prefix_id"])]
    held_logs, held_trees, held_keys = set(), set(), collections.defaultdict(set)
    startkey = lambda nodes: hashlib.sha1("|".join(str(n["key"]) for n in nodes if not n["win"]).encode()).hexdigest()
    for e in H:
        s, lg = branch(e)
        for b in s["branches"]:
            held_logs.add((e["tree_src"].split("/")[-1].replace("drc_", ""), norm(b["log"])))
        pid, nodes, decs, inc0 = load(lg)
        held_trees.add((pid, startkey(nodes)))
    out, drop = [], collections.Counter()
    for e in N:
        s, lg = branch(e)
        pid, nodes, decs, inc0 = load(lg)
        if (e["tree_src"].split("/")[-1].replace("drc_", ""), norm(e["log"])) in held_logs:
            drop["start state on a held-aside state's branch"] += 1
            continue
        if (pid, startkey(nodes)) in held_trees:
            drop["same start tree as a held-aside state"] += 1
            continue
        start = [n for n in nodes if not n["win"]]
        win = [n for n in nodes if n["win"]]
        C0 = {cls(n["design"]) for n in start if feas(n)}
        val, best, res = {}, {}, {}
        miss = 0
        for n in win:
            if not feas(n):
                continue
            k, raw = cls(n["design"]), float(n["result"]["objective"])
            if k in C0:
                continue
            if k not in val:
                o = fin(R9, pid, n["key"])
                miss += int(o is None)
                h = (o or {}).get("objective")
                val[k], best[k], res[k] = (raw if h is None else min(float(h), raw)), n["id"], (o or {}).get("residual")
            elif raw < val[k]:
                val[k], best[k] = raw, n["id"]
        sv = float(e["sv"])
        if not val:
            drop["no feasible new-class design"] += 1
            continue
        k = min(val, key=lambda x: val[x])
        if not sv - val[k] > float(res[k] or 0.0):
            drop["best new-class design not better than the start value"] += 1
            continue
        byid = {n["id"]: n for n in nodes}
        path, n = [], byid[best[k]]
        while n["win"]:
            path.append(n)
            n = byid[n["parent"]]
        path = path[::-1]
        par0 = n["id"]
        first = path[0]
        c1 = cls(first["design"])
        # value of the start tree plus the chain's first design alone
        if not feas(first):
            v1 = sv
        elif c1 in C0:
            v1 = min(sv, float(first["result"]["objective"]))
        else:
            o = fin(R9, pid, first["key"])
            h = (o or {}).get("objective")
            v1 = min(sv, float(first["result"]["objective"]) if h is None else min(float(h), float(first["result"]["objective"])))
        steps = [{"id": n["id"], "parent": n["parent"], "action_text": n.get("action_text"), "design": n["design"], "key": n["key"],
                  "class": cls(n["design"]), "sig": sig(n["design"]), "feasible": feas(n), "in_start_class": cls(n["design"]) in C0,
                  "call": n.get("call"), "decision": n.get("decision")} for n in path]
        out.append({"prefix_id": e["prefix_id"], "problem_id": pid, "group_id": e.get("group_id"), "log": e["log"], "upto": e["upto"],
                    "calls": e["calls"], "remaining": e["remaining"], "R_T": e["R_T"], "sv": sv, "tree_src": e["tree_src"],
                    "root_id": e["root_id"], "tree_stage": e["tree_stage"], "t_branch": e["t_branch"], "branch_log": lg,
                    "stratum": e["stratum"], "family": e["family"], "phase": e["phase"], "R_chain": sv - val[k], "v_star": val[k],
                    "L": len(path), "window_nodes": len(win), "par0": par0, "par0_class": cls(byid[par0]["design"]), "steps": steps, "v1": v1,
                    "first_gives_all": v1 <= val[k] + 1e-9, "turn0_is_chain0": bool(win) and win[0]["id"] == path[0]["id"],
                    "fin_missing": miss})
    with open(f"{OUT}/chains.jsonl.tmp", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    os.replace(f"{OUT}/chains.jsonl.tmp", f"{OUT}/chains.jsonl")
    verbs = lambda r: {w.split("(")[0].split("[")[-1].split(";")[-1].strip() for s in r["steps"] for w in (s["action_text"] or "").replace("; ", ";").split(";")}
    moved = lambda r: bool(verbs(r) & {"PLACE", "MOVE_SINK"})
    rep = {"T4|improve states": len(E), "held_aside": len(H), "non_held": len(N), "dropped": dict(drop), "windows": len(N) - drop["start state on a held-aside state's branch"] - drop["same start tree as a held-aside state"],
           "chains": len(out), "by_L": C(r["L"] for r in out), "boards": len({r["problem_id"] for r in out}),
           "first_gives_all": sum(r["first_gives_all"] for r in out), "first_gives_all_by_L": C(r["L"] for r in out if r["first_gives_all"]),
           "first_gives_0_by_L": C(r["L"] for r in out if r["v1"] >= r["sv"] - 1e-12),
           "chain_opens_with_27B_first_call": sum(r["turn0_is_chain0"] for r in out),
           "window_nodes_by_L": C(f"L{r['L']} of {r['window_nodes']}" for r in out),
           "R_chain_equals_R_T": sum(abs(r["R_chain"] - r["R_T"]) < 1e-9 for r in out),
           "chains_moving_a_part_or_pad": sum(moved(r) for r in out),
           "infeasible_first": sum(not r["steps"][0]["feasible"] for r in out),
           "remaining_calls_min": min(r["remaining"] for r in out), "fin_missing": sum(r["fin_missing"] for r in out),
           "suffix_states_with_4_calls_left": sum(1 for r in out for k in range(1, r["L"]) if r["remaining"] - k >= 4),
           "edits_per_step_median": sorted(s["action_text"].count("(") for r in out for s in r["steps"])[sum(r["L"] for r in out) // 2]}
    json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))
    for r in out[:3]:
        print(r["prefix_id"], r["problem_id"], "L", r["L"], [((s["action_text"] or "")[:160], s["feasible"]) for s in r["steps"]])


main()
