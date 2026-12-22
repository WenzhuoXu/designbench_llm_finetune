"""cbd1 Stream 2, step 2 (bundle python, harness_rs1 + impl on PYTHONPATH): DAgger window starts (SFT_GEMINI.md 3.2 Stream 2)
from the sibling groups of s2_groups.py (the stored update-8 rollouts of mfr1, then cbr1: the most recent first).

Start rule per cell (one start per cell, the most recent group first; within a run, groups in file order). The update-8
caches hold no T3 / T4 improve returns (the deferred finisher returns are patched after the cache is written), so every
sibling session is valued from its stored log with Stream 1's own oracle (beam_collect.oracle and _gain against the
start's beam_collect.start_value): a session "gains" exactly when a Stream 1 branch would.
  T3|improve    groups where no session gains (zero contrast), cell (problem, sigma), sigma = t3val.class_key of the
                start's current design
  T4|improve    groups where no session gains, cell (board, t4val.end_class of the start: sheets / bare / post); the
                collector (s2_collect.py) skips a start whose own basin value already reaches Stream 1's finished value
                of the board
  T1pub|repair  groups with fewer than half of the sessions reaching a raw-feasible design, cell vs|pid|names
                (harness_worker.py: the sorted names of the violated specs of the least-violation design of the start)
  T1pub|improve no stored groups in either cache (the update-8 draws hold none): no start
Every start is the prefix of session 0's log (header.branch.at_decision decisions) restored with Episode.from_log and
written as a harness log (the state the 8 sessions shared). M_RL's crossing values on a repair start: for every session,
X = w(c_feas) q_join of its first raw-feasible design (0 when none); Gate 2 admits a 27B crossing only when it beats the
largest of them.
usage: python s2_prep.py GROUPS.json OUT_DIR       -> OUT_DIR/starts/<root_id>.jsonl, OUT_DIR/roots_s2.json
"""
import json
import os
import sys
import traceback
from collections import Counter

from cbd_common import fam_of, feas, x_value


def _restore(path, upto):
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.replay import read_log
    recs = read_log(path)[0]
    env = make_env(recs[0]["problem"]["family"])
    ep, mism = Episode.from_log(recs, env, upto=upto, resolve=False)
    if mism:
        raise RuntimeError(f"replay mismatch {mism[:2]}")
    return ep, recs


def _vs_names(ep):
    from dopt_rl.reward import design_violation
    n_c = len(ep.problem.get("constraints") or [])
    cur = min(ep.nodes, key=lambda n: design_violation(n.result, n_c))
    cons = list(getattr(cur.result, "constraints", None) or [])
    return sorted(str(c.name) for c in cons if float(c.margin) < 0.0)


def _sess_oracle(args):
    import beam_collect as BC
    lp, n0, inc0 = args
    try:
        es, _ = _restore(lp, None)
        return BC.oracle(es, n0, inc0)
    except Exception:                                       # noqa: BLE001
        traceback.print_exc()
        return None


POOL = None


def main():
    global POOL
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    POOL = ProcessPoolExecutor(max_workers=int(os.environ.get("S2_PROCS", "8")), mp_context=mp.get_context("spawn"))
    gp, out = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.join(out, "starts"), exist_ok=True)
    G = json.load(open(gp))["groups"]
    seen, roots, why = set(), [], Counter()
    for gi, g in enumerate(G):
        cellname = f"{g['family']}|{g['phase0']}"
        if cellname not in ("T3|improve", "T4|improve", "T1pub|repair"):
            why[f"cell {cellname}"] += 1
            continue
        S = g["sessions"]
        if not S or "0" not in g["logs"]:
            why["no sessions / log"] += 1
            continue
        try:
            from dopt.replay import read_log
            h = read_log(g["logs"]["0"])[0][0]
            upto = int((h.get("branch") or {}).get("at_decision"))
            ep, _ = _restore(g["logs"]["0"], upto)
            if ep.problem.get("split") != "train":
                why["split"] += 1
                continue
            pid = ep.problem["problem_id"]
            fam = fam_of(ep.problem)
            if cellname == "T3|improve":
                from dopt_rl import t3val
                cell = f"T3|{pid}|{t3val.class_key(ep.nodes[ep.current].design)}"
            elif cellname == "T4|improve":
                from dopt_rl import t4val
                cell = f"T4|{pid}|{t4val.end_class(ep)}"
            else:
                names = _vs_names(ep)
                cell = f"vs|{pid}|{'+'.join(names)}"
            if cell in seen:
                why["cell already has a more recent start"] += 1
                continue
            sess = []
            for sk, lp in sorted(g["logs"].items(), key=lambda kv: int(kv[0])):
                es, _ = _restore(lp, None)
                first = next((n for n in sorted(es.nodes[len(ep.nodes):], key=lambda n: (int(n.call), n.id))
                              if feas(n)), None)
                sess.append((lp, es, first))
            mx = None
            if cellname == "T1pub|repair":
                n_x = sum(1 for _, _, f in sess if f is not None)
                if not n_x < len(sess) / 2.0:
                    why["repair: half or more crossed"] += 1
                    continue
                mx = max([x_value(es, f) if f is not None else 0.0 for _, es, f in sess] or [0.0])
            else:
                import beam_collect as BC
                tmp = os.path.join(out, "tmp_start.jsonl")
                ep.write(tmp)
                sref = POOL.submit(BC.start_value, {"state_log": tmp}).result()
                inc0 = ep.incumbent()
                if inc0 is None or sref.get("mode") != "basin":
                    why["improve: start not in basin mode"] += 1
                    continue
                outs = list(POOL.map(_sess_oracle, [(lp, len(ep.nodes), inc0.id) for lp, _, _ in sess]))
                gains = [o is not None and BC._gain(fam, "basin", sref, o) for o in outs]
                if any(o is None for o in outs):
                    why["improve: a session not valued"] += 1
                    continue
                if any(gains):
                    why["improve: contrast"] += 1
                    continue
            rid = f"S2_{g['run']}_{pid}_{len(roots):03d}"
            sp = os.path.join(out, "starts", rid + ".jsonl")
            ep.write(sp + ".tmp")
            os.replace(sp + ".tmp", sp)
            seen.add(cell)
            roots.append({"root_id": rid, "family": fam, "problem_id": pid, "log": os.path.basename(sp),
                          "seed": 500000 + len(roots), "cell": cell, "cell_kind": cellname, "run": g["run"],
                          "step": g["step"], "uid": g["uid"], "prefix_id": g["prefix_id"], "at_decision": upto,
                          "calls": int(ep.calls), "m_rl_X": mx, "sibling_logs": g["logs"],
                          "sibling_think": [[s.get("think_tokens"), s.get("think_end")] for s in S]})
            why[f"start {cellname}"] += 1
        except Exception:                                   # noqa: BLE001
            why["error"] += 1
            print("ERROR", g["uid"], traceback.format_exc()[-800:], flush=True)
    json.dump({"roots": roots, "rule": __doc__}, open(os.path.join(out, "roots_s2.json"), "w"), indent=1)
    for k, v in sorted(why.items()):
        print(k, v)


if __name__ == "__main__":
    main()
